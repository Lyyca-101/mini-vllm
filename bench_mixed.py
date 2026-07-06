"""Compare mixed scheduling and disjoint scheduling in separate subprocesses."""

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

from bench import DEFAULT_MODEL, fmt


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
    parser = argparse.ArgumentParser(description="Compare mixed and disjoint nano-vLLM offline scheduling.")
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
    parser.add_argument("--enforce-eager", dest="enforce_eager", action="store_true", default=True)
    parser.add_argument("--no-enforce-eager", dest="enforce_eager", action="store_false")
    parser.add_argument("--warmup", dest="warmup", action="store_true", default=True)
    parser.add_argument("--no-warmup", dest="warmup", action="store_false")
    parser.add_argument("--sync-step-timing", dest="sync_step_timing", action="store_true", default=True)
    parser.add_argument("--no-sync-step-timing", dest="sync_step_timing", action="store_false")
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


def run_mode(mode: str, args: argparse.Namespace, commit: str | None, out_dir: Path) -> dict[str, Any]:
    json_path = out_dir / f"{mode}.json"
    cmd = [sys.executable, "bench.py"]
    add_common_args(cmd, args)
    cmd.append("--mixed-batch" if mode == "mixed" else "--no-mixed-batch")
    cmd.extend(["--json-out", str(json_path)])

    result = subprocess.run(cmd, capture_output=True, text=True)
    payload: dict[str, Any] | None = None
    if json_path.exists():
        try:
            payload = json.loads(json_path.read_text(encoding="utf-8"))
        except Exception:
            payload = None

    return {
        "mode": mode,
        "ok": result.returncode == 0 and payload is not None,
        "command": cmd,
        "returncode": result.returncode,
        "git_commit": commit,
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


def print_comparison(mixed: dict[str, Any], disjoint: dict[str, Any]):
    headers = [
        "mode",
        "output_tokens_per_s",
        "latency_p50_s",
        "latency_p99_s",
        "ttft_p50_s",
        "ttft_p99_s",
        "tpot_p50_s",
        "tpot_p99_s",
        "steps",
        "pf/mx/dc",
        "status",
    ]
    print(" | ".join(f"{h:>18}" for h in headers))
    print("-" * (21 * len(headers)))
    for entry in [mixed, disjoint]:
        status = "OK" if entry.get("ok") else "FAILED"
        pf = get_steps(entry, "prefill_steps")
        mx = get_steps(entry, "mixed_steps")
        dc = get_steps(entry, "decode_steps")
        row = [
            entry["mode"],
            get_metric(entry, "throughput", "output_tokens_per_s"),
            get_metric(entry, "latency", "latency_p50_s"),
            get_metric(entry, "latency", "latency_p99_s"),
            get_metric(entry, "ttft", "ttft_p50_s"),
            get_metric(entry, "ttft", "ttft_p99_s"),
            get_metric(entry, "tpot", "tpot_p50_s"),
            get_metric(entry, "tpot", "tpot_p99_s"),
            get_steps(entry, "total_steps"),
            f"{pf}/{mx}/{dc}" if pf is not None else "null",
            status,
        ]
        print(" | ".join(f"{fmt(v):>18}" for v in row))


def write_json(path: str, data: dict[str, Any]):
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(data, indent=2), encoding="utf-8")


def main():
    parser = build_parser()
    args = parser.parse_args()
    commit = git_commit()
    with tempfile.TemporaryDirectory(prefix="nanovllm-mixed-bench-") as tmp:
        out_dir = Path(tmp)
        mixed = run_mode("mixed", args, commit, out_dir)
        disjoint = run_mode("disjoint", args, commit, out_dir)

    output = {
        "git_commit": commit,
        "config": {
            "model": args.model,
            "num_seqs": args.num_seqs,
            "min_input_len": args.min_input_len,
            "max_input_len": args.max_input_len,
            "min_output_len": args.min_output_len,
            "max_output_len": args.max_output_len,
            "input_len": args.input_len,
            "output_len": args.output_len,
            "seed": args.seed,
            "max_model_len": args.max_model_len,
            "enforce_eager": args.enforce_eager,
            "warmup": args.warmup,
            "sync_step_timing": args.sync_step_timing,
        },
        "mixed": mixed,
        "disjoint": disjoint,
    }
    print_comparison(mixed, disjoint)
    if args.json_out:
        write_json(args.json_out, output)


if __name__ == "__main__":
    main()
