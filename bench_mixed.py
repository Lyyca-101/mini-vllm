"""Run a heterogeneous-length workload with the unified scheduler.

This entry point intentionally performs no legacy mixed/disjoint comparison.
Historical performance baselines must use the pre-Lyyca scheduler policy
identified in docs/unified_scheduler_design.md, never the retired mixed path.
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
    "No baseline is run. Performance comparisons must use the pre-Lyyca "
    "scheduler policy at 2f214426530e2841e7d24c73ee0dfa914d62df56."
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
            "Run a heterogeneous-length nano-vLLM workload with the unified "
            "scheduler; this command does not compare against a legacy mode."
        )
    )
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--num-seqs", type=int, default=128)
    parser.add_argument("--min-input-len", type=int, default=500)
    parser.add_argument("--max-input-len", type=int, default=1000)
    parser.add_argument("--min-output-len", type=int, default=50)
    parser.add_argument("--max-output-len", type=int, default=100)
    parser.add_argument("--input-len", type=int, default=None)
    parser.add_argument("--output-len", type=int, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-model-len", type=int, default=4096)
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
        "--max-model-len", str(args.max_model_len),
    ])
    if args.input_len is not None:
        cmd.extend(["--input-len", str(args.input_len)])
    if args.output_len is not None:
        cmd.extend(["--output-len", str(args.output_len)])
    if args.enforce_eager:
        cmd.append("--enforce-eager")
    if not args.warmup:
        cmd.append("--no-warmup")
    if not args.sync_step_timing:
        cmd.append("--no-sync-step-timing")


def run_workload(args: argparse.Namespace, out_dir: Path) -> dict[str, Any]:
    json_path = out_dir / "unified.json"
    cmd = [sys.executable, "bench.py"]
    add_common_args(cmd, args)
    cmd.extend(["--json-out", str(json_path)])
    result = subprocess.run(cmd, capture_output=True, text=True)
    payload: dict[str, Any] | None = None
    if json_path.exists():
        try:
            payload = json.loads(json_path.read_text(encoding="utf-8"))
        except Exception:
            payload = None
    return {
        "mode": "unified",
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


def print_result(entry: dict[str, Any]):
    headers = [
        "mode",
        "output_tokens_per_s",
        "latency_p50_s",
        "ttft_p50_s",
        "tpot_p50_s",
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
    with tempfile.TemporaryDirectory(prefix="nanovllm-unified-bench-") as tmp:
        unified = run_workload(args, Path(tmp))
    output = {
        "benchmark_kind": "unified_heterogeneous_workload",
        "git_commit": git_commit(),
        "comparison_baseline": None,
        "baseline_note": BASELINE_NOTE,
        "unified": unified,
    }
    print(BASELINE_NOTE)
    print_result(unified)
    if args.json_out:
        write_json(args.json_out, output)


if __name__ == "__main__":
    main()
