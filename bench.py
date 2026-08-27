import argparse
import atexit
import json
import math
import os
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from nanovllm import LLM, SamplingParams


DEFAULT_MODEL = "~/huggingface/Qwen3-0.6B/"
IGNORE_EOS = True


@dataclass
class BenchmarkConfig:
    model: str = DEFAULT_MODEL
    num_seqs: int = 20
    min_input_len: int = 100
    max_input_len: int = 1024
    min_output_len: int = 100
    max_output_len: int = 1024
    input_len: int | None = None
    output_len: int | None = None
    seed: int = 0
    temperature: float = 0.6
    max_model_len: int = 4096
    max_num_batched_tokens: int | None = None
    engine_max_num_seqs: int | None = None
    gpu_memory_utilization: float = 0.9
    enforce_eager: bool = False
    decode_attention_backend: str = "flash"
    kv_cache_write_backend: str = "triton"
    rms_norm_backend: str = "torch"
    qk_norm_rope_backend: str = "torch"
    quant_gemm_backend: str = "cutlass"
    json_out: str | None = None
    warmup: bool = True
    sync_step_timing: bool = True


def percentile(values: list[float], p: float) -> float | None:
    if not values:
        return None
    sorted_values = sorted(values)
    idx = math.ceil(p / 100 * len(sorted_values)) - 1
    idx = max(0, min(idx, len(sorted_values) - 1))
    return sorted_values[idx]


def avg(values: list[float]) -> float | None:
    if not values:
        return None
    return sum(values) / len(values)


def expand_model_path(path: str) -> str:
    return os.path.expanduser(path)


def effective_range(fixed: int | None, min_value: int, max_value: int) -> tuple[int, int]:
    if fixed is not None:
        return fixed, fixed
    return min_value, max_value


def make_config_echo(config: BenchmarkConfig) -> dict[str, Any]:
    min_input, max_input = effective_range(config.input_len, config.min_input_len, config.max_input_len)
    min_output, max_output = effective_range(config.output_len, config.min_output_len, config.max_output_len)
    return {
        "model": expand_model_path(config.model),
        "num_seqs": config.num_seqs,
        "min_input_len": min_input,
        "max_input_len": max_input,
        "min_output_len": min_output,
        "max_output_len": max_output,
        "seed": config.seed,
        "temperature": config.temperature,
        "max_model_len": config.max_model_len,
        "max_num_batched_tokens": config.max_num_batched_tokens,
        "engine_max_num_seqs": config.engine_max_num_seqs,
        "gpu_memory_utilization": config.gpu_memory_utilization,
        "scheduler_policy": "unified",
        "enforce_eager": config.enforce_eager,
        "decode_attention_backend_requested": (
            config.decode_attention_backend
        ),
        "kv_cache_write_backend_requested": (
            config.kv_cache_write_backend
        ),
        "rms_norm_backend_requested": (
            config.rms_norm_backend
        ),
        "qk_norm_rope_backend_requested": (
            config.qk_norm_rope_backend
        ),
        "quant_gemm_backend_requested": (
            config.quant_gemm_backend
        ),
        "ignore_eos": IGNORE_EOS,
        "warmup": config.warmup,
        "sync_step_timing": config.sync_step_timing,
    }


def sample_token_id(rng: random.Random, vocab_size: int, special_ids: set[int]) -> int:
    for _ in range(100):
        token_id = rng.randrange(vocab_size)
        if token_id not in special_ids:
            return token_id
    return rng.randrange(vocab_size)


def make_workload(
    config: BenchmarkConfig,
    vocab_size: int,
    special_ids: set[int],
) -> list[tuple[list[int], int]]:
    min_input, max_input = effective_range(config.input_len, config.min_input_len, config.max_input_len)
    min_output, max_output = effective_range(config.output_len, config.min_output_len, config.max_output_len)
    if min_input <= 0 or max_input < min_input:
        raise ValueError("input length range must be positive and ordered")
    if min_output <= 0 or max_output < min_output:
        raise ValueError("output length range must be positive and ordered")
    if vocab_size <= 0:
        raise ValueError("vocab_size must be positive")

    rng = random.Random(config.seed)
    workload = []
    for _ in range(config.num_seqs):
        input_len = rng.randint(min_input, max_input)
        output_len = rng.randint(min_output, max_output)
        prompt = [sample_token_id(rng, vocab_size, special_ids) for _ in range(input_len)]
        workload.append((prompt, output_len))
    return workload


def sync_cuda_if_needed(enabled: bool):
    if enabled and torch.cuda.is_available():
        torch.cuda.synchronize()


def get_memory_stats() -> dict[str, int | None]:
    if not torch.cuda.is_available():
        return {
            "cuda_max_allocated_bytes": None,
            "cuda_max_reserved_bytes": None,
        }
    try:
        return {
            "cuda_max_allocated_bytes": torch.cuda.max_memory_allocated(),
            "cuda_max_reserved_bytes": torch.cuda.max_memory_reserved(),
        }
    except Exception:
        return {
            "cuda_max_allocated_bytes": None,
            "cuda_max_reserved_bytes": None,
        }


def reset_memory_stats():
    if not torch.cuda.is_available():
        return
    try:
        torch.cuda.reset_peak_memory_stats()
    except Exception:
        pass


def summarize_distribution(values: list[float], prefix: str) -> dict[str, float | None]:
    return {
        f"{prefix}_avg_s": avg(values),
        f"{prefix}_p50_s": percentile(values, 50),
        f"{prefix}_p90_s": percentile(values, 90),
        f"{prefix}_p99_s": percentile(values, 99),
    }


def execution_shape(extend_count: int, single_count: int) -> str:
    if extend_count > 0 and single_count > 0:
        return "heterogeneous"
    if extend_count > 0:
        return "extend"
    if single_count > 0:
        return "single"
    return "empty"


def make_phase_stats(steps: list[dict[str, Any]]) -> dict[str, Any]:
    single_step_times = [
        step["step_time_s"]
        for step in steps
        if step["execution_shape"] == "single"
    ]
    return {
        "scheduled_tokens": sum(
            step["total_scheduled_tokens"] for step in steps
        ),
        "extend_tokens": sum(
            step["extend_token_count"] for step in steps
        ),
        "single_tokens": sum(
            step["single_token_count"] for step in steps
        ),
        "extend_only_wall_time_s": sum(
            step["step_time_s"]
            for step in steps
            if step["execution_shape"] == "extend"
        ),
        "single_only_wall_time_s": sum(
            step["step_time_s"]
            for step in steps
            if step["execution_shape"] == "single"
        ),
        "heterogeneous_wall_time_s": sum(
            step["step_time_s"]
            for step in steps
            if step["execution_shape"] == "heterogeneous"
        ),
        "single_step_time_avg_s": avg(single_step_times),
        "single_step_time_p50_s": percentile(single_step_times, 50),
        "single_step_time_p90_s": percentile(single_step_times, 90),
    }

def make_execution_stats(steps: list[dict[str, Any]]) -> dict[str, Any]:
    fallback_reasons: dict[str, int] = {}
    for step in steps:
        reason = step["fallback_reason"]
        if reason is not None:
            fallback_reasons[reason] = fallback_reasons.get(reason, 0) + 1
    return {
        "model_forward_count": sum(
            step["model_forward_count"] for step in steps
        ),
        "graph_replay_decode_tokens": sum(
            step["graph_replay_decode_tokens"] for step in steps
        ),
        "eager_decode_tokens": sum(
            step["eager_decode_tokens"] for step in steps
        ),
        "eager_extend_tokens": sum(
            step["eager_extend_tokens"] for step in steps
        ),
        "fallback_reasons": fallback_reasons,
    }


def finish_reason(seq, eos_token_id: int | None, planned_output_tokens: int) -> str:
    actual_output_tokens = len(seq.completion_token_ids)
    if actual_output_tokens >= planned_output_tokens:
        return "length"
    if eos_token_id is not None and actual_output_tokens > 0 and seq.completion_token_ids[-1] == eos_token_id:
        return "eos"
    return "unknown"


def validate_result(result: dict[str, Any]):
    requests = result["requests"]
    steps = result["steps"]
    workload = result["workload"]

    input_total = sum(r["prompt_tokens"] for r in requests)
    output_total = sum(r["actual_output_tokens"] for r in requests)
    if input_total != workload["input_tokens_total"]:
        raise AssertionError("input token total invariant failed")
    if output_total != workload["output_tokens_total"]:
        raise AssertionError("output token total invariant failed")

    for req in requests:
        if len(req["completion_token_ids"]) != req["actual_output_tokens"]:
            raise AssertionError(
                f"request {req['request_id']} completion token count "
                "invariant failed"
            )
        if not (req["finish_time_s"] >= req["first_token_time_s"] >= req["submit_time_s"]):
            raise AssertionError(f"request {req['request_id']} time ordering invariant failed")
        if req["latency_s"] < 0 or req["ttft_s"] < 0 or req["service_ttft_s"] < 0:
            raise AssertionError(f"request {req['request_id']} negative timing invariant failed")
        if req["service_latency_s"] < 0 or req["queue_time_s"] < 0:
            raise AssertionError(f"request {req['request_id']} negative service timing invariant failed")
        expected_null_tpot = req["actual_output_tokens"] <= 1
        if (req["tpot_s"] is None) != expected_null_tpot:
            raise AssertionError(f"request {req['request_id']} TPOT null invariant failed")
        if req["tpot_s"] is not None and req["tpot_s"] < 0:
            raise AssertionError(f"request {req['request_id']} negative TPOT invariant failed")

    for step in steps:
        if step["step_time_s"] < 0:
            raise AssertionError(f"step {step['step_index']} negative step time invariant failed")
        if (
            step["extend_token_count"] + step["single_token_count"]
            != step["total_scheduled_tokens"]
        ):
            raise AssertionError(
                f"step {step['step_index']} scheduled token invariant failed"
            )
        if step["dispatcher_batch_shape"] != step["execution_shape"]:
            raise AssertionError(
                f"step {step['step_index']} batch shape invariant failed"
            )
        if step["model_forward_count"] != 1:
            raise AssertionError(
                f"step {step['step_index']} forward count invariant failed"
            )
        if (
            step["graph_replay_decode_tokens"]
            + step["eager_decode_tokens"]
            != step["single_token_count"]
        ):
            raise AssertionError(
                f"step {step['step_index']} decode placement invariant failed"
            )
        if step["eager_extend_tokens"] != step["extend_token_count"]:
            raise AssertionError(
                f"step {step['step_index']} extend placement invariant failed"
            )



def run_benchmark(config: BenchmarkConfig, llm: LLM | None = None) -> dict[str, Any]:
    owns_llm = llm is None
    if llm is None:
        model_path = expand_model_path(config.model)
        llm_kwargs = {
            "enforce_eager": config.enforce_eager,
            "max_model_len": config.max_model_len,
            "gpu_memory_utilization": config.gpu_memory_utilization,
            "decode_attention_backend": config.decode_attention_backend,
            "kv_cache_write_backend": config.kv_cache_write_backend,
            "rms_norm_backend": config.rms_norm_backend,
            "qk_norm_rope_backend": config.qk_norm_rope_backend,
            "quant_gemm_backend": config.quant_gemm_backend,
        }
        if config.max_num_batched_tokens is not None:
            llm_kwargs["max_num_batched_tokens"] = config.max_num_batched_tokens
        if config.engine_max_num_seqs is not None:
            llm_kwargs["max_num_seqs"] = config.engine_max_num_seqs
        llm = LLM(model_path, **llm_kwargs)
    try:
        vocab_size = getattr(llm.tokenizer, "vocab_size", None) or getattr(llm.model_runner.config.hf_config, "vocab_size", None)
        special_ids = set(getattr(llm.tokenizer, "all_special_ids", []) or [])
        workload = make_workload(config, int(vocab_size), special_ids)

        if config.warmup:
            warmup_prompt = workload[0][0][: min(16, len(workload[0][0]))] if workload else [0]
            warmup_prompts = [warmup_prompt] * config.num_seqs
            llm.generate(
                warmup_prompts,
                SamplingParams(
                    temperature=config.temperature,
                    ignore_eos=True,
                    max_tokens=2,
                ),
                use_tqdm=False,
            )
        torch.manual_seed(config.seed)
        reset_memory_stats()
        sync_cuda_if_needed(config.sync_step_timing)

        request_records: dict[int, dict[str, Any]] = {}
        steps: list[dict[str, Any]] = []
        benchmark_start = time.perf_counter()

        for prompt, planned_output_tokens in workload:
            submit_time_s = time.perf_counter() - benchmark_start
            seq_id = llm.add_request(
                prompt,
                SamplingParams(
                    temperature=config.temperature,
                    ignore_eos=IGNORE_EOS,
                    max_tokens=planned_output_tokens,
                ),
            )
            request_records[seq_id] = {
                "request_id": seq_id,
                "submit_time_s": submit_time_s,
                "first_scheduled_time_s": None,
                "first_token_time_s": None,
                "finish_time_s": None,
                "prompt_tokens": len(prompt),
                "planned_output_tokens": planned_output_tokens,
                "actual_output_tokens": None,
                "completion_token_ids": None,
                "finish_reason": None,
                "latency_s": None,
                "queue_time_s": None,
                "service_latency_s": None,
                "ttft_s": None,
                "service_ttft_s": None,
                "tpot_s": None,
            }

        step_index = 0
        while not llm.is_finished():
            sync_cuda_if_needed(config.sync_step_timing)
            start_perf = time.perf_counter()
            start_time_s = start_perf - benchmark_start
            scheduled_seqs, scheduler_output = llm.execute_step()
            for seq in scheduled_seqs:
                record = request_records[seq.seq_id]
                if record["first_scheduled_time_s"] is None:
                    record["first_scheduled_time_s"] = start_time_s

            extend_requests = [
                request
                for request in scheduler_output.scheduled_requests
                if request.num_scheduled_tokens > 1
            ]
            single_requests = [
                request
                for request in scheduler_output.scheduled_requests
                if request.num_scheduled_tokens == 1
            ]
            extend_token_count = sum(
                request.num_scheduled_tokens
                for request in extend_requests
            )
            single_token_count = sum(
                request.num_scheduled_tokens
                for request in single_requests
            )
            execution_metrics = llm.last_execution_metrics
            if execution_metrics is None:
                raise RuntimeError(
                    "model runner did not report execution metrics"
                )
            sync_cuda_if_needed(config.sync_step_timing)
            end_perf = time.perf_counter()
            end_time_s = end_perf - benchmark_start

            for seq in scheduled_seqs:
                record = request_records[seq.seq_id]
                actual_output_tokens = len(seq.completion_token_ids)
                if actual_output_tokens > 0 and record["first_token_time_s"] is None:
                    record["first_token_time_s"] = end_time_s
                if seq.is_finished and record["finish_time_s"] is None:
                    record["finish_time_s"] = end_time_s
                    record["actual_output_tokens"] = actual_output_tokens
                    record["completion_token_ids"] = list(seq.completion_token_ids)
                    record["finish_reason"] = finish_reason(
                        seq,
                        getattr(llm.tokenizer, "eos_token_id", None),
                        record["planned_output_tokens"],
                    )

            steps.append({
                "step_index": step_index,
                "step_id": scheduler_output.step_id,
                "execution_shape": execution_shape(
                    len(extend_requests), len(single_requests)
                ),
                "dispatcher_batch_shape": (
                    execution_metrics.batch_shape
                ),
                "start_time_s": start_time_s,
                "end_time_s": end_time_s,
                "step_time_s": end_perf - start_perf,
                "scheduled_request_count": len(
                    scheduler_output.scheduled_requests
                ),
                "extend_request_count": len(extend_requests),
                "single_request_count": len(single_requests),
                "extend_token_count": extend_token_count,
                "single_token_count": single_token_count,
                "total_scheduled_tokens": (
                    scheduler_output.total_num_scheduled_tokens
                ),
                "sampling_request_count": sum(
                    request.needs_sampling
                    for request in scheduler_output.scheduled_requests
                ),
                "running_request_count": len(llm.scheduler.running),
                "execution_plan": execution_metrics.execution_mode,
                "execution_reason": execution_metrics.decision_reason,
                "model_forward_count": execution_metrics.model_forward_count,
                "graph_replay_decode_tokens": (
                    execution_metrics.graph_replay_decode_tokens
                ),
                "eager_decode_tokens": execution_metrics.eager_decode_tokens,
                "eager_extend_tokens": execution_metrics.eager_extend_tokens,
                "fallback_reason": execution_metrics.fallback_reason,
            })
            step_index += 1

        total_time_s = time.perf_counter() - benchmark_start

        requests = []
        for record in request_records.values():
            if record["first_scheduled_time_s"] is None:
                record["first_scheduled_time_s"] = record["submit_time_s"]
            if record["first_token_time_s"] is None:
                record["first_token_time_s"] = record["finish_time_s"]
            record["latency_s"] = record["finish_time_s"] - record["submit_time_s"]
            record["queue_time_s"] = record["first_scheduled_time_s"] - record["submit_time_s"]
            record["service_latency_s"] = record["finish_time_s"] - record["first_scheduled_time_s"]
            record["ttft_s"] = record["first_token_time_s"] - record["submit_time_s"]
            record["service_ttft_s"] = record["first_token_time_s"] - record["first_scheduled_time_s"]
            if record["actual_output_tokens"] <= 1:
                record["tpot_s"] = None
            else:
                record["tpot_s"] = (
                    record["finish_time_s"] - record["first_token_time_s"]
                ) / (record["actual_output_tokens"] - 1)
            requests.append(record)
        requests.sort(key=lambda r: r["request_id"])

        input_tokens_total = sum(r["prompt_tokens"] for r in requests)
        output_tokens_total = sum(r["actual_output_tokens"] for r in requests)
        total_tokens = input_tokens_total + output_tokens_total
        request_count = len(requests)

        latencies = [r["latency_s"] for r in requests]
        ttfts = [r["ttft_s"] for r in requests]
        service_ttfts = [r["service_ttft_s"] for r in requests]
        tpots = [r["tpot_s"] for r in requests if r["tpot_s"] is not None]
        step_times = [s["step_time_s"] for s in steps]

        phase_stats = make_phase_stats(steps)
        execution_stats = make_execution_stats(steps)

        config_echo = make_config_echo(config)
        config_echo["decode_attention_backend_effective"] = getattr(
            llm.model_runner,
            "decode_attention_backend",
            config.decode_attention_backend,
        )
        config_echo["kv_cache_write_backend_effective"] = getattr(
            llm.model_runner,
            "kv_cache_write_backend",
            config.kv_cache_write_backend,
        )
        config_echo["rms_norm_backend_effective"] = getattr(
            llm.model_runner,
            "rms_norm_backend",
            config.rms_norm_backend,
        )
        config_echo["qk_norm_rope_backend_effective"] = getattr(
            llm.model_runner,
            "qk_norm_rope_backend",
            config.qk_norm_rope_backend,
        )
        config_echo["quant_gemm_backend_effective"] = getattr(
            llm.model_runner,
            "quant_gemm_backend",
            config.quant_gemm_backend,
        )
        result = {
            "config": config_echo,
            "workload": {
                "request_count": request_count,
                "input_tokens_total": input_tokens_total,
                "input_tokens_avg": input_tokens_total / request_count if request_count else None,
                "output_tokens_total": output_tokens_total,
                "output_tokens_avg": output_tokens_total / request_count if request_count else None,
                "total_tokens": total_tokens,
            },
            "metrics": {
                "throughput": {
                    "requests_per_s": request_count / total_time_s if total_time_s > 0 else None,
                    "output_tokens_per_s": output_tokens_total / total_time_s if total_time_s > 0 else None,
                    "total_tokens_per_s": total_tokens / total_time_s if total_time_s > 0 else None,
                },
                "latency": summarize_distribution(latencies, "latency"),
                "ttft": summarize_distribution(ttfts, "ttft"),
                "service_ttft": summarize_distribution(service_ttfts, "service_ttft"),
                "tpot": summarize_distribution(tpots, "tpot"),
                "scheduler": {
                    "total_steps": len(steps),
                    "extend_steps": sum(
                        1 for s in steps
                        if s["execution_shape"] == "extend"
                    ),
                    "heterogeneous_steps": sum(
                        1 for s in steps
                        if s["execution_shape"] == "heterogeneous"
                    ),
                    "single_steps": sum(
                        1 for s in steps
                        if s["execution_shape"] == "single"
                    ),
                    "step_time_avg_s": avg(step_times),
                    "step_time_p50_s": percentile(step_times, 50),
                    "step_time_p90_s": percentile(step_times, 90),
                    "step_time_p99_s": percentile(step_times, 99),
                },
                "execution": execution_stats,
                "phase_stats": phase_stats,
                "memory": get_memory_stats(),
            },
            "steps": steps,
            "requests": requests,
        }
        validate_result(result)
        return result
    finally:
        if owns_llm:
            try:
                atexit.unregister(llm.exit)
            except Exception:
                pass
            try:
                llm.exit()
            except Exception:
                pass


def fmt(value: Any, precision: int = 4) -> str:
    if value is None:
        return "null"
    if isinstance(value, float):
        return f"{value:.{precision}f}"
    return str(value)


def print_section(title: str, rows: list[tuple[str, Any]]):
    print(title)
    width = max(len(k) for k, _ in rows) if rows else 0
    for key, value in rows:
        print(f"  {key:<{width}} : {fmt(value)}")
    print()


def print_result(result: dict[str, Any]):
    config = result["config"]
    workload = result["workload"]
    metrics = result["metrics"]
    scheduler = metrics["scheduler"]
    execution = metrics["execution"]
    phase_stats = metrics["phase_stats"]
    memory = metrics["memory"]

    print_section("Config", list(config.items()))
    print_section("Workload", list(workload.items()))
    print_section("Throughput", list(metrics["throughput"].items()))
    print_section("Latency", list(metrics["latency"].items()))
    print_section("TTFT", list(metrics["ttft"].items()))
    print_section("Service TTFT", list(metrics["service_ttft"].items()))
    print_section("TPOT", list(metrics["tpot"].items()))
    print_section("Scheduler", list(scheduler.items()))
    print_section("Execution", list(execution.items()))
    print_section("Phase stats", list(phase_stats.items()))
    print_section("Memory", list(memory.items()))


def write_json(path: str, data: dict[str, Any]):
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(data, indent=2), encoding="utf-8")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Offline benchmark for nano-vLLM.")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--num-seqs", type=int, default=20)
    parser.add_argument("--min-input-len", type=int, default=100)
    parser.add_argument("--max-input-len", type=int, default=1024)
    parser.add_argument("--min-output-len", type=int, default=100)
    parser.add_argument("--max-output-len", type=int, default=1024)
    parser.add_argument("--input-len", type=int, default=None)
    parser.add_argument("--output-len", type=int, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--max-model-len", type=int, default=4096)
    parser.add_argument("--max-num-batched-tokens", type=int, default=None)
    parser.add_argument("--engine-max-num-seqs", type=int, default=None)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.9)
    parser.add_argument("--enforce-eager", action="store_true")
    parser.add_argument(
        "--decode-attention-backend",
        choices=("flash", "cutlass"),
        default="flash",
    )
    parser.add_argument(
        "--kv-cache-write-backend",
        choices=("triton", "cutlass"),
        default="triton",
    )
    parser.add_argument(
        "--rms-norm-backend",
        choices=("torch", "cutlass"),
        default="torch",
    )
    parser.add_argument(
        "--qk-norm-rope-backend",
        choices=("torch", "cutlass"),
        default="torch",
    )
    parser.add_argument(
        "--quant-gemm-backend",
        choices=("triton", "cutlass", "auto"),
        default="cutlass",
    )
    parser.add_argument("--json-out", default=None)
    parser.add_argument("--warmup", dest="warmup", action="store_true", default=True)
    parser.add_argument("--no-warmup", dest="warmup", action="store_false")
    parser.add_argument("--sync-step-timing", dest="sync_step_timing", action="store_true", default=True)
    parser.add_argument("--no-sync-step-timing", dest="sync_step_timing", action="store_false")
    return parser


def config_from_args(args: argparse.Namespace) -> BenchmarkConfig:
    values = vars(args)
    return BenchmarkConfig(**values)


def main():
    parser = build_parser()
    config = config_from_args(parser.parse_args())
    result = run_benchmark(config)
    print_result(result)
    if config.json_out:
        write_json(config.json_out, result)


if __name__ == "__main__":
    main()
