"""Compare prefill-first and unified schedulers on one online workload.

Both policies run in fresh processes with identical workload arguments. The
baseline reproduces the scheduler policy before Lyyca-101, not the retired
mixed scheduler implementation.
"""

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

from bench import DEFAULT_MODEL, fmt


BASELINE_NOTE = (
    "Baseline policy: prefill-first scheduling from commit "
    "2f214426530e2841e7d24c73ee0dfa914d62df56."
)


def git_commit() -> str | None:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        )
        return result.stdout.strip()
    except Exception:
        return None


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Compare prefill-first and unified schedulers on the same "
            "deterministic online-arrival workload."
        )
    )
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--num-seqs", type=int, default=8)
    parser.add_argument("--min-input-len", type=int, default=128)
    parser.add_argument("--max-input-len", type=int, default=384)
    parser.add_argument("--min-output-len", type=int, default=16)
    parser.add_argument("--max-output-len", type=int, default=32)
    parser.add_argument("--input-len", type=int, default=None)
    parser.add_argument("--output-len", type=int, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--temperature", type=float, default=1e-5)
    parser.add_argument("--max-model-len", type=int, default=4096)
    parser.add_argument("--max-num-batched-tokens", type=int, default=None)
    parser.add_argument("--engine-max-num-seqs", type=int, default=None)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.9)
    parser.add_argument("--prompt-source", choices=("random", "text"), default="text")
    parser.add_argument("--initial-num-seqs", type=int, default=4)
    parser.add_argument("--late-arrival-step", type=int, default=2)
    parser.add_argument("--decode-attention-backend", choices=("flash", "cutlass"), default="flash")
    parser.add_argument("--kv-cache-write-backend", choices=("triton", "cutlass"), default="triton")
    parser.add_argument("--rms-norm-backend", choices=("torch", "cutlass"), default="torch")
    parser.add_argument("--qk-norm-rope-backend", choices=("torch", "cutlass"), default="torch")
    parser.add_argument("--quant-gemm-backend", choices=("triton", "cutlass", "auto"), default="cutlass")
    parser.add_argument(
        "--execution-policy",
        choices=("single_forward", "split_graph_eager"),
        default="single_forward",
    )
    parser.add_argument(
        "--enforce-eager",
        dest="enforce_eager",
        action="store_true",
        default=True,
    )
    parser.add_argument(
        "--no-enforce-eager",
        dest="enforce_eager",
        action="store_false",
    )
    parser.add_argument(
        "--warmup", dest="warmup", action="store_true", default=True
    )
    parser.add_argument(
        "--no-warmup", dest="warmup", action="store_false"
    )
    parser.add_argument(
        "--sync-step-timing",
        dest="sync_step_timing",
        action="store_true",
        default=True,
    )
    parser.add_argument(
        "--no-sync-step-timing",
        dest="sync_step_timing",
        action="store_false",
    )
    parser.add_argument("--json-out", default=None)
    return parser


def add_common_args(cmd: list[str], args: argparse.Namespace):
    cmd.extend([
        "--model", args.model,
        "--num-seqs", str(args.num_seqs),
        "--min-input-len", str(args.min_input_len),
        "--max-input-len", str(args.max_input_len),
        "--min-output-len", str(args.min_output_len),
        "--max-output-len", str(args.max_output_len),
        "--seed", str(args.seed),
        "--temperature", str(args.temperature),
        "--max-model-len", str(args.max_model_len),
        "--gpu-memory-utilization", str(args.gpu_memory_utilization),
        "--prompt-source", args.prompt_source,
        "--initial-num-seqs", str(args.initial_num_seqs),
        "--late-arrival-step", str(args.late_arrival_step),
        "--decode-attention-backend", args.decode_attention_backend,
        "--kv-cache-write-backend", args.kv_cache_write_backend,
        "--rms-norm-backend", args.rms_norm_backend,
        "--qk-norm-rope-backend", args.qk_norm_rope_backend,
        "--quant-gemm-backend", args.quant_gemm_backend,
        "--execution-policy", args.execution_policy,
    ])
    if args.input_len is not None:
        cmd.extend(["--input-len", str(args.input_len)])
    if args.output_len is not None:
        cmd.extend(["--output-len", str(args.output_len)])
    if args.max_num_batched_tokens is not None:
        cmd.extend(["--max-num-batched-tokens", str(args.max_num_batched_tokens)])
    if args.engine_max_num_seqs is not None:
        cmd.extend(["--engine-max-num-seqs", str(args.engine_max_num_seqs)])
    if args.enforce_eager:
        cmd.append("--enforce-eager")
    if not args.warmup:
        cmd.append("--no-warmup")
    if not args.sync_step_timing:
        cmd.append("--no-sync-step-timing")


def run_workload(
    args: argparse.Namespace,
    out_dir: Path,
    policy: str,
) -> dict[str, Any]:
    json_path = out_dir / f"{policy}.json"
    cmd = [sys.executable, "bench.py"]
    add_common_args(cmd, args)
    cmd.extend(["--scheduler-policy", policy, "--json-out", str(json_path)])
    result = subprocess.run(cmd, capture_output=True, text=True)
    payload: dict[str, Any] | None = None
    if json_path.exists():
        try:
            payload = json.loads(json_path.read_text(encoding="utf-8"))
        except Exception:
            payload = None
    return {
        "mode": policy,
        "ok": result.returncode == 0 and payload is not None,
        "command": cmd,
        "returncode": result.returncode,
        "stdout_tail": result.stdout[-4000:],
        "stderr_tail": result.stderr[-4000:],
        "result": payload,
    }


def get_metric(entry: dict[str, Any], section: str, key: str) -> Any:
    if not entry.get("ok"):
        return None
    return entry["result"]["metrics"][section][key]


def get_steps(entry: dict[str, Any], key: str) -> Any:
    if not entry.get("ok"):
        return None
    return entry["result"]["metrics"]["scheduler"][key]


def metric_ratio(
    numerator: float | None,
    denominator: float | None,
) -> float | None:
    if numerator is None or denominator in {None, 0}:
        return None
    return numerator / denominator


def make_comparison(
    baseline: dict[str, Any],
    unified: dict[str, Any],
) -> dict[str, float | None]:
    baseline_itl = get_metric(baseline, "initial_itl", "initial_itl_p99_s")
    unified_itl = get_metric(unified, "initial_itl", "initial_itl_p99_s")
    return {
        "unified_over_prefill_first_output_tokens_per_s": metric_ratio(
            get_metric(unified, "throughput", "output_tokens_per_s"),
            get_metric(baseline, "throughput", "output_tokens_per_s"),
        ),
        "unified_over_prefill_first_initial_itl_p99": metric_ratio(
            unified_itl, baseline_itl
        ),
        "unified_minus_prefill_first_initial_itl_p99_s": (
            None
            if unified_itl is None or baseline_itl is None
            else unified_itl - baseline_itl
        ),
    }


def print_result(entry: dict[str, Any]):
    headers = [
        "mode",
        "output_tokens_per_s",
        "latency_p50_s",
        "ttft_p50_s",
        "tpot_p50_s",
        "initial_itl_p99_s",
        "steps",
        "extend/heterogeneous/single",
        "status",
    ]
    counts = "/".join(
        str(get_steps(entry, key))
        for key in ("extend_steps", "heterogeneous_steps", "single_steps")
    )
    row = [
        entry["mode"],
        get_metric(entry, "throughput", "output_tokens_per_s"),
        get_metric(entry, "latency", "latency_p50_s"),
        get_metric(entry, "ttft", "ttft_p50_s"),
        get_metric(entry, "tpot", "tpot_p50_s"),
        get_metric(entry, "initial_itl", "initial_itl_p99_s"),
        get_steps(entry, "total_steps"),
        counts,
        "OK" if entry.get("ok") else "FAILED",
    ]
    print(" | ".join(f"{header:>28}" for header in headers))
    print("-" * (31 * len(headers)))
    print(" | ".join(f"{fmt(value):>28}" for value in row))


def write_json(path: str, data: dict[str, Any]):
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(data, indent=2), encoding="utf-8")


def main():
    args = build_parser().parse_args()
    with tempfile.TemporaryDirectory(prefix="nanovllm-scheduler-ab-") as tmp:
        out_dir = Path(tmp)
        baseline = run_workload(args, out_dir, "prefill_first")
        unified = run_workload(args, out_dir, "unified")
    output = {
        "benchmark_kind": "scheduler_policy_online_arrival_ab",
        "git_commit": git_commit(),
        "comparison_baseline": {
            "policy": "prefill_first",
            "source_commit": "2f214426530e2841e7d24c73ee0dfa914d62df56",
        },
        "baseline_note": BASELINE_NOTE,
        "comparison": make_comparison(baseline, unified),
        "prefill_first": baseline,
        "unified": unified,
    }
    print(BASELINE_NOTE)
    print_result(baseline)
    print_result(unified)
    if args.json_out:
        write_json(args.json_out, output)
    if not baseline["ok"] or not unified["ok"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
