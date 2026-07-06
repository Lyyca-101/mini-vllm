import argparse
import atexit
import json
import traceback
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

from bench import BenchmarkConfig, DEFAULT_MODEL, expand_model_path, fmt, run_benchmark
from nanovllm import LLM


DEFAULT_SEQ_COUNTS = "128,160,192,224,256"


def parse_seq_counts(value: str) -> list[int]:
    counts = []
    for part in value.split(","):
        part = part.strip()
        if not part:
            continue
        count = int(part)
        if count <= 0:
            raise ValueError("seq counts must be positive")
        counts.append(count)
    if not counts:
        raise ValueError("at least one seq count is required")
    return counts


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run nano-vLLM offline benchmark over num_seqs sweep.")
    parser.add_argument("--seq-counts", default=DEFAULT_SEQ_COUNTS)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--min-input-len", type=int, default=100)
    parser.add_argument("--max-input-len", type=int, default=1024)
    parser.add_argument("--min-output-len", type=int, default=100)
    parser.add_argument("--max-output-len", type=int, default=1024)
    parser.add_argument("--input-len", type=int, default=None)
    parser.add_argument("--output-len", type=int, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-model-len", type=int, default=4096)
    parser.add_argument("--enforce-eager", action="store_true")
    parser.add_argument("--mixed-batch", dest="mixed_batch", action="store_true", default=True)
    parser.add_argument("--no-mixed-batch", dest="mixed_batch", action="store_false")
    parser.add_argument("--warmup", dest="warmup", action="store_true", default=True)
    parser.add_argument("--no-warmup", dest="warmup", action="store_false")
    parser.add_argument("--sync-step-timing", dest="sync_step_timing", action="store_true", default=True)
    parser.add_argument("--no-sync-step-timing", dest="sync_step_timing", action="store_false")
    parser.add_argument("--json-out", default=None)
    return parser


def base_config_from_args(args: argparse.Namespace) -> BenchmarkConfig:
    return BenchmarkConfig(
        model=args.model,
        num_seqs=0,
        min_input_len=args.min_input_len,
        max_input_len=args.max_input_len,
        min_output_len=args.min_output_len,
        max_output_len=args.max_output_len,
        input_len=args.input_len,
        output_len=args.output_len,
        seed=args.seed,
        max_model_len=args.max_model_len,
        enforce_eager=args.enforce_eager,
        mixed_batch=args.mixed_batch,
        json_out=None,
        warmup=args.warmup,
        sync_step_timing=args.sync_step_timing,
    )


def run_case(base_config: BenchmarkConfig, num_seqs: int, llm: LLM) -> dict[str, Any]:
    config = replace(base_config, num_seqs=num_seqs)
    try:
        result = run_benchmark(config, llm=llm)
        return {
            "ok": True,
            "num_seqs": num_seqs,
            "config": asdict(config),
            "result": result,
        }
    except Exception as exc:
        return {
            "ok": False,
            "num_seqs": num_seqs,
            "config": asdict(config),
            "error_type": type(exc).__name__,
            "error": str(exc),
            "traceback": traceback.format_exc(),
        }


def metric(case: dict[str, Any], section: str, key: str) -> Any:
    if not case.get("ok"):
        return None
    return case["result"]["metrics"][section][key]


def scheduler_metric(case: dict[str, Any], key: str) -> Any:
    if not case.get("ok"):
        return None
    return case["result"]["metrics"]["scheduler"][key]


def print_results(cases: list[dict[str, Any]]):
    headers = [
        "num_seqs",
        "output_tokens_per_s",
        "total_tokens_per_s",
        "latency_p50_s",
        "latency_p99_s",
        "ttft_p50_s",
        "ttft_p99_s",
        "tpot_p50_s",
        "tpot_p99_s",
        "total_steps",
        "status",
        "error_type",
        "error",
    ]
    print(" | ".join(f"{h:>18}" for h in headers))
    print("-" * (21 * len(headers)))
    for case in cases:
        status = "OK" if case.get("ok") else "FAILED"
        row = [
            case["num_seqs"],
            metric(case, "throughput", "output_tokens_per_s"),
            metric(case, "throughput", "total_tokens_per_s"),
            metric(case, "latency", "latency_p50_s"),
            metric(case, "latency", "latency_p99_s"),
            metric(case, "ttft", "ttft_p50_s"),
            metric(case, "ttft", "ttft_p99_s"),
            metric(case, "tpot", "tpot_p50_s"),
            metric(case, "tpot", "tpot_p99_s"),
            scheduler_metric(case, "total_steps"),
            status,
            case.get("error_type"),
            shorten(case.get("error")),
        ]
        print(" | ".join(f"{fmt(v):>18}" for v in row))


def shorten(value: Any, limit: int = 80) -> Any:
    if value is None:
        return None
    text = str(value).replace("\n", " ")
    if len(text) <= limit:
        return text
    return text[: limit - 3] + "..."


def write_json(path: str, data: dict[str, Any]):
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(data, indent=2), encoding="utf-8")


def close_llm(llm: LLM):
    try:
        atexit.unregister(llm.exit)
    except Exception:
        pass
    try:
        llm.exit()
    except Exception:
        pass


def main():
    parser = build_parser()
    args = parser.parse_args()
    seq_counts = parse_seq_counts(args.seq_counts)
    base_config = base_config_from_args(args)
    model_path = expand_model_path(base_config.model)

    llm = LLM(
        model_path,
        enforce_eager=base_config.enforce_eager,
        max_model_len=base_config.max_model_len,
    )
    cases = []
    try:
        for num_seqs in seq_counts:
            case = run_case(base_config, num_seqs, llm)
            cases.append(case)
            print_results([case])
    finally:
        close_llm(llm)

    output = {
        "sweep_seed_policy": "same_seed_each_case",
        "seq_counts": seq_counts,
        "base_config": asdict(base_config),
        "cases": cases,
    }
    print()
    print_results(cases)
    if args.json_out:
        write_json(args.json_out, output)


if __name__ == "__main__":
    main()
