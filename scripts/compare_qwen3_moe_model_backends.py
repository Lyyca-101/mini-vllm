"""Compare hybrid-best and all-CUTLASS Qwen3-MoE model backends."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = Path("/opt/models/Qwen3-30B-A3B-GPTQ-Int4")
PROFILES = {
    "hybrid_best": {
        "decode_attention_backend": "flash",
        "kv_cache_write_backend": "cutlass",
        "rms_norm_backend": "cutlass",
        "qk_norm_rope_backend": "cutlass",
        "quant_gemm_backend": "triton",
    },
    "all_cutlass": {
        "decode_attention_backend": "cutlass",
        "kv_cache_write_backend": "cutlass",
        "rms_norm_backend": "cutlass",
        "qk_norm_rope_backend": "cutlass",
        "quant_gemm_backend": "cutlass",
    },
}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=(
            "Run isolated mini-vLLM processes for hybrid-best and "
            "all-CUTLASS Qwen3-MoE backends."
        )
    )
    parser.add_argument("model_dir", type=Path, nargs="?", default=DEFAULT_MODEL)
    parser.add_argument("--num-seqs", type=int, default=4)
    parser.add_argument("--input-len", type=int, default=128)
    parser.add_argument("--output-len", type=int, default=16)
    parser.add_argument("--max-model-len", type=int, default=512)
    parser.add_argument("--max-num-batched-tokens", type=int, default=512)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.5)
    parser.add_argument("--temperature", type=float, default=1e-5)
    parser.add_argument("--seed", type=int, default=20260920)
    parser.add_argument("--json-out", type=Path)
    return parser.parse_args(argv)


def _metric(result: dict[str, Any], *path: str) -> float:
    value: Any = result
    for key in path:
        value = value[key]
    if value is None:
        raise ValueError(f"metric {'.'.join(path)} is null")
    return float(value)


def _speedup(
    baseline: dict[str, Any],
    candidate: dict[str, Any],
    path: tuple[str, ...],
    higher_is_better: bool,
) -> float:
    baseline_value = _metric(baseline, *path)
    candidate_value = _metric(candidate, *path)
    if baseline_value <= 0 or candidate_value <= 0:
        raise ValueError(f"metric {'.'.join(path)} must be positive")
    if higher_is_better:
        return candidate_value / baseline_value
    return baseline_value / candidate_value


def _completion_tokens(result: dict[str, Any]) -> list[list[int]]:
    requests = sorted(result["requests"], key=lambda item: item["request_id"])
    return [request["completion_token_ids"] for request in requests]


def compare_results(
    hybrid_best: dict[str, Any],
    all_cutlass: dict[str, Any],
) -> dict[str, Any]:
    baseline_tokens = _completion_tokens(hybrid_best)
    candidate_tokens = _completion_tokens(all_cutlass)
    matching_requests = sum(
        expected == actual
        for expected, actual in zip(baseline_tokens, candidate_tokens)
    )
    same_request_count = len(baseline_tokens) == len(candidate_tokens)
    token_ids_equal = (
        same_request_count and matching_requests == len(baseline_tokens)
    )
    speedups = {
        "output_tokens_per_s": _speedup(
            hybrid_best,
            all_cutlass,
            ("metrics", "throughput", "output_tokens_per_s"),
            higher_is_better=True,
        ),
        "total_tokens_per_s": _speedup(
            hybrid_best,
            all_cutlass,
            ("metrics", "throughput", "total_tokens_per_s"),
            higher_is_better=True,
        ),
        "ttft_p50_s": _speedup(
            hybrid_best,
            all_cutlass,
            ("metrics", "ttft", "ttft_p50_s"),
            higher_is_better=False,
        ),
        "tpot_p50_s": _speedup(
            hybrid_best,
            all_cutlass,
            ("metrics", "tpot", "tpot_p50_s"),
            higher_is_better=False,
        ),
        "decode_step_time_p50_s": _speedup(
            hybrid_best,
            all_cutlass,
            ("metrics", "phase_stats", "decode_step_time_p50_s"),
            higher_is_better=False,
        ),
    }
    return {
        "baseline": "hybrid_best",
        "candidate": "all_cutlass",
        "speedup_definition": (
            "candidate throughput / baseline throughput; "
            "baseline latency / candidate latency"
        ),
        "speedup_gt_1_favors": "all_cutlass",
        "speedups": speedups,
        "matching_request_count": matching_requests,
        "request_count": len(baseline_tokens),
        "completion_token_ids_equal": token_ids_equal,
    }


def _benchmark_command(
    args: argparse.Namespace,
    profile: dict[str, str],
    json_out: Path,
) -> list[str]:
    return [
        sys.executable,
        str(ROOT / "bench.py"),
        "--model",
        str(args.model_dir),
        "--num-seqs",
        str(args.num_seqs),
        "--input-len",
        str(args.input_len),
        "--output-len",
        str(args.output_len),
        "--max-model-len",
        str(args.max_model_len),
        "--max-num-batched-tokens",
        str(args.max_num_batched_tokens),
        "--engine-max-num-seqs",
        str(args.num_seqs),
        "--gpu-memory-utilization",
        str(args.gpu_memory_utilization),
        "--temperature",
        str(args.temperature),
        "--seed",
        str(args.seed),
        "--enforce-eager",
        "--decode-attention-backend",
        profile["decode_attention_backend"],
        "--kv-cache-write-backend",
        profile["kv_cache_write_backend"],
        "--rms-norm-backend",
        profile["rms_norm_backend"],
        "--qk-norm-rope-backend",
        profile["qk_norm_rope_backend"],
        "--quant-gemm-backend",
        profile["quant_gemm_backend"],
        "--json-out",
        str(json_out),
    ]


def _run_profile(
    name: str,
    args: argparse.Namespace,
    json_out: Path,
) -> dict[str, Any]:
    print(f"running profile: {name}", flush=True)
    completed = subprocess.run(
        _benchmark_command(args, PROFILES[name], json_out),
        cwd=ROOT,
        text=True,
        capture_output=True,
    )
    if completed.returncode != 0:
        if completed.stdout:
            print(completed.stdout, file=sys.stderr)
        if completed.stderr:
            print(completed.stderr, file=sys.stderr)
        raise RuntimeError(
            f"profile {name} failed with exit code {completed.returncode}"
        )
    return json.loads(json_out.read_text(encoding="utf-8"))


def main(argv=None):
    args = parse_args(argv)
    if not args.model_dir.is_dir():
        print(f"error: model directory not found: {args.model_dir}", file=sys.stderr)
        return 2
    if args.output_len <= 1:
        print("error: --output-len must be greater than 1 for TPOT", file=sys.stderr)
        return 2
    if args.max_num_batched_tokens < args.max_model_len:
        print(
            "error: --max-num-batched-tokens must be >= --max-model-len",
            file=sys.stderr,
        )
        return 2

    try:
        with tempfile.TemporaryDirectory(
            prefix="qwen3-moe-model-ab-"
        ) as temp_dir:
            temp_path = Path(temp_dir)
            hybrid_best = _run_profile(
                "hybrid_best",
                args,
                temp_path / "hybrid_best.json",
            )
            all_cutlass = _run_profile(
                "all_cutlass",
                args,
                temp_path / "all_cutlass.json",
            )
        comparison = compare_results(hybrid_best, all_cutlass)
    except (OSError, RuntimeError, ValueError, json.JSONDecodeError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2

    payload = {
        "schema_version": 1,
        "benchmark": "qwen3_moe_minivllm_backend_ab",
        "profiles": PROFILES,
        "comparison": comparison,
        "results": {
            "hybrid_best": hybrid_best,
            "all_cutlass": all_cutlass,
        },
        "passed": comparison["completion_token_ids_equal"],
    }
    serialized = json.dumps(payload, indent=2, sort_keys=True)
    print(serialized)
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(serialized + "\n", encoding="utf-8")
    return 0 if payload["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
