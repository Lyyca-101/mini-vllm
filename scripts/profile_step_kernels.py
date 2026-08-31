"""Per-kernel GPU time breakdown of mini-vLLM decode steps.

Companion to profile_step_phases.py: the phase profiler showed the b4 decode
step is kernel-bound (~21ms forward, <0.5ms host phases), so the next lever
depends on knowing WHICH kernels hold the time. Nsight Compute counters are
unavailable in this container (ERR_NVGPUCTRPERM), but kineto/CUPTI kernel
activity records are not, so this script aggregates device kernel durations
by name over the decode-only steps of a fixed workload.

Method: warm up unprofiled, run the extend step unprofiled, then profile
every decode step (execute_step + sync) in one window and divide the summed
kernel time by the step count. CUDA-graph replayed kernels appear in kineto
on this stack; if they did not, the total would collapse far below the
forward time and the run should be repeated with --enforce-eager (device
kernel times are identical, eager only adds launch gaps).
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

# Ordered keyword tables: the first category whose keyword appears in the
# (case-insensitive) kernel name wins. Names are matched against demangled
# kineto kernel names, e.g. "(anonymous namespace)::grouped_w4a16_kernel<
# true, false, false, 2048, 4096, 16>(...)" for the dense entry.
CATEGORY_KEYWORDS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("dense_grouped_w4a16", (
        "grouped_w4a16_kernel<true",
        "dense_w4a16_split_reduce",
    )),
    ("moe_grouped_w4a16", ("grouped_w4a16_kernel<false",)),
    ("moe_metadata", ("grouped_w4a16_metadata",)),
    ("moe_router", ("router",)),
    ("moe_dispatch", ("dispatch",)),
    # Specific kernel name: flash attention's splitkv *combine* kernel must
    # not land here (the generic "combine" keyword would claim it first).
    ("moe_combine", ("moe_combine_kernel",)),
    ("moe_swiglu", ("swiglu",)),
    ("rms_norm", ("rms_norm",)),
    ("qk_norm_rope", ("qk_norm", "rope")),
    ("attention", ("flash", "fmha", "attn", "paged_decode", "mha")),
    ("kv_cache_write", ("kv_cache",)),
    ("sampler", ("sampl", "multinomial", "argmax", "softmax_kernel")),
    ("memcpy", ("memcpy", "memset")),
)


def categorize_kernel(name: str) -> str:
    lowered = name.lower()
    for category, keywords in CATEGORY_KEYWORDS:
        for keyword in keywords:
            if keyword in lowered:
                return category
    return "other"


def aggregate_kernel_times(
    per_kernel: dict[str, tuple[int, float]],
    step_count: int,
) -> dict[str, Any]:
    """Roll per-kernel (count, total microseconds) up into a JSON payload."""
    if step_count <= 0:
        raise ValueError("step_count must be positive")
    kernels = []
    categories: dict[str, dict[str, float]] = defaultdict(
        lambda: {"count_per_step": 0.0, "us_per_step": 0.0}
    )
    for name, (count, total_us) in per_kernel.items():
        category = categorize_kernel(name)
        categories[category]["count_per_step"] += count / step_count
        categories[category]["us_per_step"] += total_us / step_count
        kernels.append(
            {
                "name": name,
                "category": category,
                "count_per_step": count / step_count,
                "us_per_step": total_us / step_count,
            }
        )
    kernels.sort(key=lambda row: row["us_per_step"], reverse=True)
    total_us_per_step = sum(row["us_per_step"] for row in kernels)
    category_rows = [
        {"category": category, **values}
        for category, values in sorted(
            categories.items(), key=lambda item: -item[1]["us_per_step"]
        )
    ]
    for row in category_rows:
        row["pct_of_total"] = (
            row["us_per_step"] / total_us_per_step
            if total_us_per_step
            else 0.0
        )
    return {
        "step_count": step_count,
        "total_kernel_us_per_step": total_us_per_step,
        "categories": category_rows,
        "kernels": kernels,
    }


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Aggregate per-kernel GPU time of mini-vLLM decode steps on a "
            "fixed workload (final recommended backend combo)."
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
    parser.add_argument("--skip-steps", type=int, default=1,
                        help="Unprofiled leading steps (the extend step).")
    parser.add_argument(
        "--profile-phase",
        choices=("decode", "extend"),
        default="decode",
        help=(
            "decode: profile everything after --skip-steps (default); "
            "extend: profile only the first step (the prefill forward)"
        ),
    )
    parser.add_argument("--top-k", type=int, default=25)
    parser.add_argument("--json-out", type=Path)
    return parser.parse_args(argv)


def make_prompt(tokenizer, prompt_len: int) -> list[int]:
    text = (
        "Profile the per-kernel device time of a small language model "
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
    from torch.profiler import ProfilerActivity, profile

    from nanovllm import LLM, SamplingParams

    if not torch.cuda.is_available():
        print("error: CUDA is required for kernel profiling", file=sys.stderr)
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

    def run_workload(max_new_tokens: int) -> None:
        prompt = make_prompt(llm.tokenizer, args.prompt_len)
        for _ in range(args.num_seqs):
            llm.add_request(
                prompt,
                SamplingParams(
                    temperature=0.01,
                    ignore_eos=True,
                    max_tokens=max_new_tokens,
                ),
            )
        while not llm.is_finished():
            llm.execute_step()
            torch.cuda.synchronize()

    # Warmup with a short throwaway workload, then the measured run.
    run_workload(max(2, args.warmup_steps))
    torch.manual_seed(0)

    measured_tokens = args.max_new_tokens
    prompt = make_prompt(llm.tokenizer, args.prompt_len)
    for _ in range(args.num_seqs):
        llm.add_request(
            prompt,
            SamplingParams(
                temperature=0.01,
                ignore_eos=True,
                max_tokens=measured_tokens,
            ),
        )
    # Decode profiling: the leading extend step(s) run before the profiler
    # window opens so their prefill kernels stay out of the numerator as
    # well as the denominator. Extend profiling inverts the window: it
    # covers only the first step (the one-shot prefill forward) and drains
    # the remaining decode steps unprofiled.
    prof = profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA])
    start_at = 0 if args.profile_phase == "extend" else args.skip_steps
    max_window = 1 if args.profile_phase == "extend" else 0  # 0 = unbounded
    steps_done = 0
    window_steps = 0
    profiler_started = False
    while not llm.is_finished():
        if steps_done == start_at:
            prof.start()
            profiler_started = True
        llm.execute_step()
        torch.cuda.synchronize()
        steps_done += 1
        if profiler_started:
            window_steps += 1
            if max_window != 0 and window_steps >= max_window:
                prof.stop()
                profiler_started = False
                while not llm.is_finished():
                    llm.execute_step()
                    torch.cuda.synchronize()
                break
    if profiler_started:
        prof.stop()
    profiled_steps = window_steps
    if profiled_steps <= 0:
        print("error: no steps left in the profiler window", file=sys.stderr)
        return 2

    per_kernel: dict[str, tuple[int, float]] = defaultdict(lambda: [0, 0.0])
    for event in prof.events():
        if str(getattr(event, "device_type", "")).endswith("CUDA"):
            self_us = float(getattr(event, "self_device_time_total", 0.0))
            if self_us > 0.0:
                per_kernel[event.name][0] += 1
                per_kernel[event.name][1] += self_us
    per_kernel = {
        name: (counts, total_us) for name, (counts, total_us) in per_kernel.items()
    }

    payload = aggregate_kernel_times(
        {name: tuple(value) for name, value in per_kernel.items()},
        profiled_steps,
    )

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

    result = {
        "benchmark_kind": "step_kernel_profile",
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
            "skip_steps": args.skip_steps,
            "profile_phase": args.profile_phase,
            "decode_attention_backend": llm.model_runner.decode_attention_backend,
            "kv_cache_write_backend": llm.model_runner.kv_cache_write_backend,
            "rms_norm_backend": llm.model_runner.rms_norm_backend,
            "qk_norm_rope_backend": llm.model_runner.qk_norm_rope_backend,
            "quant_gemm_backend": llm.model_runner.quant_gemm_backend,
        },
        "note": (
            "us_per_step divides summed device kernel time by the profiled "
            "decode steps; the window also contains sampler and glue kernels"
        ),
        **payload,
    }

    print(f"profiled decode steps: {profiled_steps}")
    print(
        f"total kernel time per step: "
        f"{result['total_kernel_us_per_step'] / 1e3:.2f} ms"
    )
    print(f"{'category':>22} | {'us/step':>9} | {'pct':>6}")
    for row in result["categories"]:
        print(
            f"{row['category']:>22} | {row['us_per_step']:>9.1f} | "
            f"{row['pct_of_total'] * 100:>5.1f}%"
        )
    print(f"-- top {args.top_k} kernels --")
    for row in result["kernels"][: args.top_k]:
        print(
            f"{row['us_per_step']:>9.1f} us  x{row['count_per_step']:>6.1f}  "
            f"[{row['category']}] {row['name'][:110]}"
        )

    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(
            json.dumps(result, indent=2), encoding="utf-8"
        )
        print(f"written to {args.json_out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
