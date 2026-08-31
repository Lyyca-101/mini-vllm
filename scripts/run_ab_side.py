"""Run one side (mini-vLLM or upstream vLLM) of the fair A/B benchmark.

Each invocation loads one engine (recording cold weight-load time), runs an
optional warmup, then measures one fixed workload whose prompts are given as
explicit token IDs so both sides see byte-identical inputs. The payload
written to --out records per-request token IDs and timings, engine echo, and
side-specific attribution stats. P0.2 harness from
docs/qwen3_moe_cutlass_handoff.md.

Heavy imports (torch/vllm/nanovllm) happen inside the side functions so the
module itself stays importable for unit tests in any environment.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import sys
import time
from pathlib import Path
from typing import Any


def normalize_omp_threads() -> None:
    """Avoid libgomp rejecting an OMP_NUM_THREADS=0 environment default."""
    try:
        valid = int(os.environ.get("OMP_NUM_THREADS", "")) > 0
    except ValueError:
        valid = False
    if not valid:
        os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run one mini-vLLM or upstream vLLM measurement for the "
            "cross-framework A/B benchmark."
        )
    )
    parser.add_argument("--side", choices=("minivllm", "vllm"), required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--workload", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20260920)
    parser.add_argument("--temperature", type=float, default=0.01)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.5)
    parser.add_argument(
        "--enforce-eager",
        dest="enforce_eager",
        action="store_true",
        default=False,
    )
    parser.add_argument(
        "--no-warmup", dest="warmup", action="store_false", default=True
    )
    parser.add_argument(
        "--quantization",
        choices=("auto", "gptq", "gptq_marlin"),
        default="gptq_marlin",
        help="upstream vLLM quantization backend (vllm side only)",
    )
    return parser.parse_args(argv)


def summarize_requests(
    requests: list[dict[str, Any]],
) -> dict[str, Any]:
    """Derive per-run latency distributions from per-request records."""
    ttfts = [r["ttft_s"] for r in requests if r["ttft_s"] is not None]
    tpots = [r["tpot_s"] for r in requests if r["tpot_s"] is not None]
    ttfts_sorted = sorted(ttfts)
    ttft_p90_index = (
        max(0, math.ceil(0.9 * len(ttfts_sorted)) - 1)
        if ttfts_sorted
        else None
    )
    return {
        "ttft_p50_s": statistics.median(ttfts) if ttfts else None,
        "ttft_p90_s": (
            ttfts_sorted[ttft_p90_index] if ttfts_sorted else None
        ),
        "tpot_p50_s": statistics.median(tpots) if tpots else None,
        "first_token_wall_s": (
            min(r["first_token_s"] for r in requests if r["first_token_s"] is not None)
            if any(r["first_token_s"] is not None for r in requests)
            else None
        ),
    }


def run_minivllm(args: argparse.Namespace, workload: dict[str, Any]) -> dict[str, Any]:
    import torch

    from nanovllm import LLM, SamplingParams

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the mini-vLLM A/B side")

    prompts = workload["prompts_token_ids"]
    output_len = workload["output_len"]
    batch = len(prompts)

    free_before, _ = torch.cuda.mem_get_info()
    load_start = time.perf_counter()
    llm = LLM(
        args.model,
        max_model_len=workload["max_model_len"],
        max_num_seqs=batch,
        max_num_batched_tokens=workload["max_num_batched_tokens"],
        gpu_memory_utilization=args.gpu_memory_utilization,
        enforce_eager=args.enforce_eager,
        decode_attention_backend="flash",
        kv_cache_write_backend="cutlass",
        rms_norm_backend="cutlass",
        qk_norm_rope_backend="cutlass",
        quant_gemm_backend="auto",
    )
    load_s = time.perf_counter() - load_start
    free_after, _ = torch.cuda.mem_get_info()

    runner = llm.model_runner
    engine_echo = {
        "side": "minivllm",
        "load_s": load_s,
        "load_memory_delta_bytes": max(0, free_before - free_after),
        "device_name": torch.cuda.get_device_name(0),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "vllm_version": None,
        "enforce_eager": args.enforce_eager,
        "seed": args.seed,
        "temperature": args.temperature,
        "gpu_memory_utilization": args.gpu_memory_utilization,
        "max_num_seqs": batch,
        "max_num_batched_tokens": workload["max_num_batched_tokens"],
        "decode_attention_backend": getattr(
            runner, "decode_attention_backend", None
        ),
        "kv_cache_write_backend": getattr(
            runner, "kv_cache_write_backend", None
        ),
        "rms_norm_backend": getattr(runner, "rms_norm_backend", None),
        "qk_norm_rope_backend": getattr(
            runner, "qk_norm_rope_backend", None
        ),
        "quant_gemm_backend": getattr(runner, "quant_gemm_backend", None),
        "captured_graph_batch_sizes": sorted(getattr(runner, "graphs", {})),
    }

    if args.warmup:
        warmup_ids = [prompts[0][:16]] * batch
        llm.generate(
            warmup_ids,
            SamplingParams(
                temperature=args.temperature,
                ignore_eos=True,
                max_tokens=2,
            ),
            use_tqdm=False,
        )
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    torch.manual_seed(args.seed)

    request_records: dict[int, dict[str, Any]] = {}
    benchmark_start = time.perf_counter()
    for index, prompt_ids in enumerate(prompts):
        seq_id = llm.add_request(
            prompt_ids,
            SamplingParams(
                temperature=args.temperature,
                ignore_eos=True,
                max_tokens=output_len,
            ),
        )
        request_records[seq_id] = {
            "index": index,
            "prompt_len": len(prompt_ids),
            "output_token_ids": None,
            "submit_s": time.perf_counter() - benchmark_start,
            "first_token_s": None,
            "finish_s": None,
            "ttft_s": None,
            "tpot_s": None,
            "_observed": 0,
        }

    steps = []
    while not llm.is_finished():
        metrics = llm.last_execution_metrics
        step_start = time.perf_counter()
        scheduled, scheduler_output = llm.execute_step()
        torch.cuda.synchronize()
        step_end = time.perf_counter()
        now = step_end - benchmark_start
        for seq in scheduled:
            record = request_records[seq.seq_id]
            produced = len(seq.completion_token_ids) - record["_observed"]
            if produced > 0:
                if record["first_token_s"] is None:
                    record["first_token_s"] = now
                record["_observed"] += produced
            if seq.is_finished and record["finish_s"] is None:
                record["finish_s"] = now
                record["output_token_ids"] = list(seq.completion_token_ids)
        if metrics is not None:
            steps.append({
                "step_time_s": step_end - step_start,
                "execution_shape": metrics.batch_shape,
                "execution_reason": metrics.decision_reason,
                "model_forward_count": metrics.model_forward_count,
                "graph_replay_decode_tokens": (
                    metrics.graph_replay_decode_tokens
                ),
                "eager_decode_tokens": metrics.eager_decode_tokens,
                "eager_extend_tokens": metrics.eager_extend_tokens,
                "scheduled_tokens": scheduler_output.total_num_scheduled_tokens,
            })
    wall_s = time.perf_counter() - benchmark_start

    requests = []
    for record in request_records.values():
        record.pop("_observed", None)
        if record["first_token_s"] is not None:
            record["ttft_s"] = record["first_token_s"] - record["submit_s"]
        if record["finish_s"] is not None and record["first_token_s"] is not None:
            count = len(record["output_token_ids"] or [])
            if count > 1:
                record["tpot_s"] = (
                    record["finish_s"] - record["first_token_s"]
                ) / (count - 1)
        requests.append(record)
    requests.sort(key=lambda r: r["index"])

    output_tokens = sum(len(r["output_token_ids"] or []) for r in requests)
    payload = {
        "case_id": workload["case_id"],
        "engine": engine_echo,
        "requests": requests,
        "latency": summarize_requests(requests),
        "totals": {
            "request_count": batch,
            "prompt_tokens": sum(len(p) for p in prompts),
            "output_tokens": output_tokens,
            "wall_s": wall_s,
            "output_tokens_per_s": (
                output_tokens / wall_s if wall_s > 0 else None
            ),
        },
        "steps": steps,
        "step_summary": {
            "step_count": len(steps),
            "model_forward_count": sum(
                s["model_forward_count"] for s in steps
            ),
            "graph_replay_decode_tokens": sum(
                s["graph_replay_decode_tokens"] for s in steps
            ),
            "eager_decode_tokens": sum(
                s["eager_decode_tokens"] for s in steps
            ),
            "eager_extend_tokens": sum(
                s["eager_extend_tokens"] for s in steps
            ),
        },
        "memory": {
            "torch_max_allocated_bytes": torch.cuda.max_memory_allocated(),
            "torch_max_reserved_bytes": torch.cuda.max_memory_reserved(),
        },
        "attribution": {
            "model_forward_time_s": None,
            "scheduler_time_s": None,
        },
    }
    return payload


def run_vllm(args: argparse.Namespace, workload: dict[str, Any]) -> dict[str, Any]:
    import torch
    import vllm
    from vllm.engine.arg_utils import EngineArgs
    from vllm.inputs import TokensPrompt
    from vllm.sampling_params import SamplingParams
    from vllm.usage.usage_lib import UsageContext
    from vllm.v1.engine.async_llm import AsyncLLM

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the upstream vLLM A/B side")

    prompts = workload["prompts_token_ids"]
    output_len = workload["output_len"]
    batch = len(prompts)

    engine_args = EngineArgs(
        model=args.model,
        tokenizer=args.model,
        task="generate",
        dtype="auto",
        quantization=(
            None if args.quantization == "auto" else args.quantization
        ),
        tensor_parallel_size=1,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=workload["max_model_len"],
        max_num_seqs=batch,
        max_num_batched_tokens=workload["max_num_batched_tokens"],
        enforce_eager=args.enforce_eager,
        seed=args.seed,
        trust_remote_code=False,
    )
    vllm_config = engine_args.create_engine_config()
    free_before, _ = torch.cuda.mem_get_info()
    load_start = time.perf_counter()
    llm = AsyncLLM.from_vllm_config(
        vllm_config=vllm_config,
        usage_context=UsageContext.ENGINE_CONTEXT,
        disable_log_requests=True,
        disable_log_stats=True,
    )
    load_s = time.perf_counter() - load_start
    free_after, _ = torch.cuda.mem_get_info()
    try:
        return _measure_vllm(
            llm, args, workload, load_s, free_before, free_after,
            vllm_config,
        )
    finally:
        try:
            llm.shutdown()
        except Exception:
            pass


def _measure_vllm(
    llm,
    args: argparse.Namespace,
    workload: dict[str, Any],
    load_s: float,
    free_before: int,
    free_after: int,
    vllm_config=None,
) -> dict[str, Any]:
    import asyncio

    import torch
    import vllm
    from vllm.inputs import TokensPrompt
    from vllm.sampling_params import SamplingParams

    prompts = workload["prompts_token_ids"]
    output_len = workload["output_len"]
    batch = len(prompts)

    try:
        quant_echo = str(vllm_config.model_config.quantization)
    except Exception:
        quant_echo = None

    engine_echo = {
        "side": "vllm",
        "load_s": load_s,
        "load_memory_delta_bytes": max(0, free_before - free_after),
        "device_name": torch.cuda.get_device_name(0),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "vllm_version": vllm.__version__,
        "enforce_eager": args.enforce_eager,
        "seed": args.seed,
        "temperature": args.temperature,
        "gpu_memory_utilization": args.gpu_memory_utilization,
        "max_num_seqs": batch,
        "max_num_batched_tokens": workload["max_num_batched_tokens"],
        "quantization_requested": args.quantization,
        "quantization_effective": quant_echo,
        "timing_source": "client-side chunk timestamps over AsyncLLM stream",
    }

    def make_sampling(max_tokens: int) -> SamplingParams:
        return SamplingParams(
            max_tokens=max_tokens,
            temperature=args.temperature,
            top_p=1.0,
            top_k=-1,
            seed=args.seed,
            ignore_eos=True,
        )

    async def consume(prompt: list[int], max_tokens: int, request_id: str,
                      benchmark_start: float | None = None):
        """Stream one request, timestamping first/last chunk arrivals.

        Returns (record, finish_wall_from_start). When benchmark_start is
        None the caller only wants the warmup consumed.
        """
        record = {
            "index": 0,
            "prompt_len": len(prompt),
            "output_token_ids": [],
            "submit_s": None,
            "first_token_s": None,
            "finish_s": None,
            "ttft_s": None,
            "tpot_s": None,
        }
        if benchmark_start is not None:
            record["submit_s"] = time.perf_counter() - benchmark_start
        seen = 0
        async for output in llm.generate(
            TokensPrompt(prompt_token_ids=prompt),
            make_sampling(max_tokens),
            request_id=request_id,
        ):
            ids = output.outputs[0].token_ids
            now = time.perf_counter()
            if len(ids) > seen:
                seen = len(ids)
                if record["first_token_s"] is None:
                    record["first_token_s"] = (
                        now - (benchmark_start or 0.0)
                        if benchmark_start is not None else now
                    )
                record["output_token_ids"] = list(ids)
            record["finish_s"] = now - (benchmark_start or 0.0) \
                if benchmark_start is not None else now
        count = len(record["output_token_ids"])
        if count > 1 and record["first_token_s"] is not None:
            record["tpot_s"] = (
                record["finish_s"] - record["first_token_s"]
            ) / (count - 1)
        if record["first_token_s"] is not None \
                and record["submit_s"] is not None:
            record["ttft_s"] = record["first_token_s"] - record["submit_s"]
        return record

    async def orchestrate() -> tuple[list[dict[str, Any]], float]:
        # AsyncLLM's output handler is bound to one event loop, so warmup
        # and measurement must share this single asyncio.run().
        if args.warmup:
            stamp = time.perf_counter_ns()
            await asyncio.gather(*(
                consume(prompts[0][:16], 2, f"warmup-{stamp}-{i}")
                for i in range(min(batch, 4))
            ))
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        benchmark_start = time.perf_counter()
        records = await asyncio.gather(*(
            consume(
                prompt,
                output_len,
                f"ab-{workload['case_id']}-{index}",
                benchmark_start=benchmark_start,
            )
            for index, prompt in enumerate(prompts)
        ))
        wall_s = time.perf_counter() - benchmark_start
        requests = []
        for index, record in enumerate(records):
            record["index"] = index
            requests.append(record)
        return requests, wall_s

    requests, wall_s = asyncio.run(orchestrate())

    output_tokens = sum(len(r["output_token_ids"]) for r in requests)
    payload = {
        "case_id": workload["case_id"],
        "engine": engine_echo,
        "requests": requests,
        "latency": summarize_requests(requests),
        "totals": {
            "request_count": batch,
            "prompt_tokens": sum(len(p) for p in prompts),
            "output_tokens": output_tokens,
            "wall_s": wall_s,
            "output_tokens_per_s": (
                output_tokens / wall_s if wall_s > 0 else None
            ),
        },
        "steps": None,
        "step_summary": None,
        "memory": {
            "torch_max_allocated_bytes": torch.cuda.max_memory_allocated(),
            "torch_max_reserved_bytes": torch.cuda.max_memory_reserved(),
        },
        "attribution": {
            "model_forward_time_s": None,
            "scheduler_time_s": None,
        },
    }
    return payload


def main(argv=None) -> int:
    args = parse_args(argv)
    normalize_omp_threads()
    # The mini-vLLM side needs the repository root on sys.path because this
    # script lives under scripts/ while the kernels package does not.
    repo_root = str(Path(__file__).resolve().parent.parent)
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)
    workload = json.loads(Path(args.workload).read_text(encoding="utf-8"))
    if args.side == "minivllm":
        payload = run_minivllm(args, workload)
    else:
        payload = run_vllm(args, workload)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    totals = payload["totals"]
    print(
        f"[{args.side}] {payload['case_id']}: "
        f"{totals['output_tokens_per_s']:.2f} out tok/s, "
        f"ttft_p50={payload['latency']['ttft_p50_s']}, "
        f"load={payload['engine']['load_s']:.1f}s",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
