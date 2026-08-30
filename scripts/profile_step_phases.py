"""Profile per-phase host and GPU time of mini-vLLM decode steps.

Diagnostic for the P0.2 attribution (docs/kernel_notes/vs_vllm_ab.md): the
A800 A/B showed mini-vLLM TPOT is flat across batch sizes at ~76-81ms while
upstream vLLM scales, pointing at batch-independent per-step host work. This
script wraps the engine's own methods (no engine code changes) with
perf_counter timers and CUDA events, runs a fixed prefill+decode workload,
and reports mean/p50/p90 per phase for extend and single steps separately.

Phases:
  schedule           Scheduler.schedule (Python admission/range/reserve)
  prepare_inputs     ModelRunner.prepare_inputs (input/layout building)
  run_model_cpu      ModelRunner.run_model CPU wall (descriptor/plan/replay submit)
  forward_gpu        CUDA-event time of the model forward (incl. graph replay)
  sampler            Sampler call (pinned temp upload + sampling kernel submit)
  commit             Scheduler.commit_step (KV publish / token append)
  step_wall          whole execute_step wall clock
  residual           step_wall - measured phases (glue + .tolist() sync wait,
                    which absorbs the GPU tail)
"""

from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any


PHASES = (
    "schedule",
    "prepare_inputs",
    "run_model_cpu",
    "forward_gpu",
    "sampler",
    "commit",
    "step_wall",
    "residual",
)


def percentile(values: list[float], p: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = max(0, min(len(ordered) - 1, int(p / 100 * len(ordered) + 0.5) - 1))
    return ordered[index]


def summarize_phase_times(
    phase_times: dict[str, dict[str, list[float]]],
) -> dict[str, dict[str, Any]]:
    """Aggregate per-phase per-shape samples into mean/p50/p90 summaries."""
    summary: dict[str, dict[str, Any]] = {}
    for shape, phases in phase_times.items():
        shape_summary: dict[str, Any] = {
            "step_count": len(phases.get("step_wall", [])),
        }
        for phase in PHASES:
            samples = phases.get(phase, [])
            if not samples:
                continue
            shape_summary[phase] = {
                "mean_ms": statistics.mean(samples) * 1000,
                "p50_ms": percentile(samples, 50) * 1000,
                "p90_ms": percentile(samples, 90) * 1000,
            }
        summary[shape] = shape_summary
    return summary


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Profile per-phase host/GPU time of mini-vLLM steps on a fixed "
            "prefill+decode workload (final recommended backend combo)."
        )
    )
    parser.add_argument("model")
    parser.add_argument("--num-seqs", type=int, default=4)
    parser.add_argument("--prompt-len", type=int, default=128)
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--max-model-len", type=int, default=512)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.5)
    parser.add_argument("--enforce-eager", action="store_true")
    parser.add_argument("--warmup-steps", type=int, default=4)
    parser.add_argument("--json-out", type=Path)
    return parser.parse_args(argv)


def make_prompt(tokenizer, prompt_len: int) -> list[int]:
    # Fixed deterministic content; exact text does not matter for phase
    # timing, only the token count does.
    text = (
        "Profile the per-step host overhead of a small language model "
        "inference engine during decode."
    )
    ids = tokenizer.encode(text, add_special_tokens=False)
    repeats = (prompt_len + len(ids) - 1) // len(ids)
    return (ids * repeats)[:prompt_len]


def main(argv=None) -> int:
    args = parse_args(argv)
    repo_root = Path(__file__).resolve().parent.parent
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))

    import torch

    from nanovllm import LLM, SamplingParams

    if not torch.cuda.is_available():
        print("error: CUDA is required for phase profiling", file=sys.stderr)
        return 2

    llm = LLM(
        args.model,
        max_model_len=args.max_model_len,
        max_num_seqs=args.num_seqs,
        max_num_batched_tokens=max(512, args.num_seqs * args.prompt_len),
        gpu_memory_utilization=args.gpu_memory_utilization,
        enforce_eager=args.enforce_eager,
        decode_attention_backend="flash",
        kv_cache_write_backend="cutlass",
        rms_norm_backend="cutlass",
        qk_norm_rope_backend="cutlass",
        quant_gemm_backend="auto",
    )
    runner = llm.model_runner
    scheduler = llm.scheduler

    phase_times: dict[str, defaultdict[str, list[float]]] = {
        "extend": defaultdict(list),
        "single": defaultdict(list),
        "heterogeneous": defaultdict(list),
    }
    pending_gpu: list[tuple[str, object, object]] = []
    current_shape = ["single"]

    original_schedule = scheduler.schedule
    original_commit = scheduler.commit_step
    original_prepare = runner.prepare_inputs
    original_run_model = runner.run_model
    original_sampler = runner.sampler
    measuring = [False]

    def shape_from_output(output) -> str:
        extend = sum(
            1 for request in output.scheduled_requests
            if request.num_scheduled_tokens > 1
        )
        single = sum(
            1 for request in output.scheduled_requests
            if request.num_scheduled_tokens == 1
        )
        if extend and single:
            return "heterogeneous"
        if extend:
            return "extend"
        return "single"

    def record(shape: str, phase: str, seconds: float) -> None:
        if measuring[0]:
            phase_times[shape][phase].append(seconds)

    def wrapped_schedule():
        start = time.perf_counter()
        output = original_schedule()
        # The step's shape is only knowable from its own scheduler output;
        # set it here so every later wrapper in this step attributes to the
        # right bucket (the previous off-by-one misfiled all phases).
        current_shape[0] = shape_from_output(output)
        record(current_shape[0], "schedule", time.perf_counter() - start)
        return output

    def wrapped_commit(scheduler_output, runner_output):
        start = time.perf_counter()
        result = original_commit(scheduler_output, runner_output)
        record(current_shape[0], "commit", time.perf_counter() - start)
        return result

    def wrapped_prepare(scheduler_output):
        start = time.perf_counter()
        result = original_prepare(scheduler_output)
        record(current_shape[0], "prepare_inputs", time.perf_counter() - start)
        return result

    def wrapped_run_model(input_ids, positions, descriptor):
        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)
        start = time.perf_counter()
        start_event.record()
        result = original_run_model(input_ids, positions, descriptor)
        end_event.record()
        record(current_shape[0], "run_model_cpu", time.perf_counter() - start)
        pending_gpu.append((current_shape[0], start_event, end_event))
        return result

    class SamplerProxy:
        def __init__(self, inner):
            self._inner = inner

        def __call__(self, *sampler_args, **sampler_kwargs):
            start = time.perf_counter()
            result = self._inner(*sampler_args, **sampler_kwargs)
            record(current_shape[0], "sampler", time.perf_counter() - start)
            return result

        def __getattr__(self, name):
            return getattr(self._inner, name)

    scheduler.schedule = wrapped_schedule
    scheduler.commit_step = wrapped_commit
    runner.prepare_inputs = wrapped_prepare
    runner.run_model = wrapped_run_model
    runner.sampler = SamplerProxy(original_sampler)

    def run_workload(measured: bool) -> None:
        prompt = make_prompt(llm.tokenizer, args.prompt_len)
        for _ in range(args.num_seqs):
            llm.add_request(
                prompt,
                SamplingParams(
                    temperature=0.01,
                    ignore_eos=True,
                    max_tokens=args.max_new_tokens,
                ),
            )
        measuring[0] = measured
        try:
            while not llm.is_finished():
                step_start = time.perf_counter()
                llm.execute_step()
                torch.cuda.synchronize()
                step_wall = time.perf_counter() - step_start
                record(current_shape[0], "step_wall", step_wall)
                # Collect CUDA event timings now that the device is idle.
                while pending_gpu:
                    event_shape, start_event, end_event = pending_gpu.pop(0)
                    record(
                        event_shape,
                        "forward_gpu",
                        start_event.elapsed_time(end_event) / 1000,
                    )
        finally:
            measuring[0] = False
            pending_gpu.clear()

    try:
        # Warmup with a short throwaway workload, then the measured run.
        args.max_new_tokens, saved_tokens = (
            max(2, args.warmup_steps),
            args.max_new_tokens,
        )
        run_workload(measured=False)
        args.max_new_tokens = saved_tokens
        phase_times.clear()
        phase_times.update({
            "extend": defaultdict(list),
            "single": defaultdict(list),
            "heterogeneous": defaultdict(list),
        })
        torch.manual_seed(0)
        run_workload(measured=True)
    finally:
        scheduler.schedule = original_schedule
        scheduler.commit_step = original_commit
        runner.prepare_inputs = original_prepare
        runner.run_model = original_run_model
        runner.sampler = original_sampler

    # Step wall minus the wrapped phases lands in residual; .tolist() inside
    # ModelRunner.run() is the biggest expected component (it syncs on the
    # forward + sampler GPU tail).
    phase_order = (
        "schedule", "prepare_inputs", "run_model_cpu", "sampler", "commit",
    )
    for phases in phase_times.values():
        walls = phases.get("step_wall", [])
        if not walls:
            continue
        aligned = all(
            len(phases.get(phase, [])) == len(walls)
            for phase in phase_order
        )
        if not aligned:
            continue
        for index, wall in enumerate(walls):
            total_known = sum(
                phases[phase][index] for phase in phase_order
            )
            phases["residual"].append(max(0.0, wall - total_known))

    def git_commit() -> str | None:
        try:
            return subprocess.run(
                ["git", "rev-parse", "HEAD"],
                capture_output=True,
                text=True,
                check=True,
                cwd=str(repo_root),
            ).stdout.strip()
        except Exception:
            return None

    summary = summarize_phase_times(
        {shape: dict(phases) for shape, phases in phase_times.items()}
    )
    payload = {
        "benchmark_kind": "step_phase_profile",
        "schema_version": 1,
        "git_commit": git_commit(),
        "device_name": torch.cuda.get_device_name(0),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "config": {
            "model": args.model,
            "num_seqs": args.num_seqs,
            "prompt_len": args.prompt_len,
            "max_new_tokens": args.max_new_tokens,
            "enforce_eager": args.enforce_eager,
            "decode_attention_backend": runner.decode_attention_backend,
            "kv_cache_write_backend": runner.kv_cache_write_backend,
            "rms_norm_backend": runner.rms_norm_backend,
            "qk_norm_rope_backend": runner.qk_norm_rope_backend,
            "quant_gemm_backend": runner.quant_gemm_backend,
            "captured_graph_batch_sizes": sorted(getattr(runner, "graphs", {})),
        },
        "phase_definitions": {
            "residual": (
                "step_wall minus wrapped phases; contains engine glue and "
                "the .tolist() sync that waits on the GPU tail"
            ),
        },
        "phases": summary,
    }
    print(json.dumps(summary, indent=2))
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(
            json.dumps(payload, indent=2), encoding="utf-8"
        )
        print(f"written to {args.json_out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
