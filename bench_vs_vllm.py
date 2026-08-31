"""Fair A/B driver: mini-vLLM vs upstream vLLM on identical workloads.

P0.2 harness from docs/qwen3_moe_cutlass_handoff.md. The driver encodes the
fixed text prompts once (so both sides receive byte-identical token IDs),
then runs each side in a fresh subprocess with its own interpreter: mini-vLLM
uses the final candidate stack (flash decode attention + CUTLASS periphery +
W4A16 auto, CUDA graphs on), upstream vLLM runs gptq_marlin. Every run
records cold engine load separately from the warm measured generation, keeps
raw output token IDs, and side order alternates across repeats. All pure
helpers are unit-testable without vllm or a GPU.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from bench import TEXT_PROMPTS, fmt


DEFAULT_MODEL = "/root/autodl-fs/models/Qwen3-30B-A3B-GPTQ-Int4"
DEFAULT_CASES = "1:128:64,4:128:64,16:512:64,4:2048:64"
DEFAULT_REPEATS = 3
DEFAULT_SEED = 20260920
# vLLM clamps any temperature below 0.01 up to 0.01, so both sides use
# 0.01 to keep sampling symmetric (still effectively greedy).
DEFAULT_TEMPERATURE = 0.01
DEFAULT_GPU_MEMORY_UTILIZATION = 0.5
DEFAULT_VLLM_PYTHON = "/root/autodl-fs/venvs/qwen-vllm/bin/python"
DEFAULT_RAW_DIR = "docs/kernel_notes/results/vs_vllm_ab_raw"
DEFAULT_JSON_OUT = "docs/kernel_notes/results/vs_vllm_ab.json"
DEFAULT_RUNNER = "scripts/run_ab_side.py"
DEFAULT_TIMEOUT_S = 2400
MODEL_SLACK_TOKENS = 64
MIN_BATCHED_TOKENS = 512
SIDES = ("minivllm", "vllm")
AGGREGATED_METRICS = (
    "load_s",
    "ttft_p50_s",
    "ttft_p90_s",
    "tpot_p50_s",
    "output_tokens_per_s",
    "torch_max_allocated_bytes",
)


@dataclass(frozen=True)
class CaseSpec:
    batch: int
    prompt_len: int
    output_len: int

    @property
    def case_id(self) -> str:
        return f"b{self.batch}_p{self.prompt_len}_o{self.output_len}"

    @property
    def max_model_len(self) -> int:
        return self.prompt_len + self.output_len + MODEL_SLACK_TOKENS

    @property
    def max_num_batched_tokens(self) -> int:
        return max(MIN_BATCHED_TOKENS, self.batch * self.prompt_len)


@dataclass(frozen=True)
class RunSpec:
    order_index: int
    repeat_index: int
    case_index: int
    case: CaseSpec
    side: str


def parse_case_spec(value: str) -> list[CaseSpec]:
    cases: list[CaseSpec] = []
    seen: set[tuple[int, int, int]] = set()
    for part in value.split(","):
        part = part.strip()
        if not part:
            continue
        fields = part.split(":")
        if len(fields) != 3:
            raise ValueError(
                f"case {part!r} must be batch:prompt:output"
            )
        try:
            batch, prompt_len, output_len = (int(f) for f in fields)
        except ValueError as exc:
            raise ValueError(f"case {part!r} fields must be integers") from exc
        if batch <= 0 or prompt_len <= 0 or output_len < 2:
            raise ValueError(
                f"case {part!r} needs positive batch/prompt and output >= 2"
            )
        triple = (batch, prompt_len, output_len)
        if triple in seen:
            continue
        seen.add(triple)
        cases.append(CaseSpec(*triple))
    if not cases:
        raise ValueError("at least one case is required")
    return cases


def build_prompt_ids(text: str, tokenizer, prompt_len: int) -> list[int]:
    source = tokenizer.encode(text, add_special_tokens=False)
    if not source:
        raise ValueError("tokenizer produced no tokens for benchmark text")
    repeats = (prompt_len + len(source) - 1) // len(source)
    return (source * repeats)[:prompt_len]


def build_workload(
    case: CaseSpec,
    texts: tuple[str, ...],
    tokenizer,
) -> dict[str, Any]:
    prompts = [
        build_prompt_ids(texts[index % len(texts)], tokenizer, case.prompt_len)
        for index in range(case.batch)
    ]
    return {
        "case_id": case.case_id,
        "batch": case.batch,
        "prompt_len": case.prompt_len,
        "output_len": case.output_len,
        "max_model_len": case.max_model_len,
        "max_num_batched_tokens": case.max_num_batched_tokens,
        "prompts_token_ids": prompts,
    }


def build_run_plan(cases: list[CaseSpec], repeats: int) -> list[RunSpec]:
    if repeats < 1:
        raise ValueError("repeats must be >= 1")
    plan: list[RunSpec] = []
    order_index = 0
    for repeat_index in range(repeats):
        for case_index, case in enumerate(cases):
            sides = SIDES if (repeat_index + case_index) % 2 == 0 else SIDES[::-1]
            for side in sides:
                plan.append(RunSpec(
                    order_index=order_index,
                    repeat_index=repeat_index,
                    case_index=case_index,
                    case=case,
                    side=side,
                ))
                order_index += 1
    return plan


def run_paths(raw_dir: Path, spec: RunSpec) -> tuple[Path, Path]:
    case_dir = raw_dir / spec.case.case_id
    workload_path = case_dir / "workload.json"
    out_path = case_dir / f"{spec.side}_r{spec.repeat_index}.json"
    return workload_path, out_path


def build_side_command(
    interpreter: str,
    runner: Path,
    workload_path: Path,
    out_path: Path,
    args: argparse.Namespace,
    side: str,
) -> list[str]:
    command = [
        interpreter,
        "-B",
        str(runner),
        "--side", side,
        "--model", args.model,
        "--workload", str(workload_path),
        "--out", str(out_path),
        "--seed", str(args.seed),
        "--temperature", str(args.temperature),
        "--gpu-memory-utilization", str(args.gpu_memory_utilization),
    ]
    if args.enforce_eager:
        command.append("--enforce-eager")
    if not args.warmup:
        command.append("--no-warmup")
    if side == "vllm":
        command.extend(["--quantization", args.quantization])
    return command


def validate_payload(
    workload: dict[str, Any],
    payload: dict[str, Any],
    side: str,
) -> None:
    if payload.get("case_id") != workload["case_id"]:
        raise ValueError(
            f"payload case_id {payload.get('case_id')!r} does not match "
            f"workload {workload['case_id']!r}"
        )
    engine = payload.get("engine") or {}
    if engine.get("side") != side:
        raise ValueError(f"payload was not produced by the {side} runner")
    requests = payload.get("requests") or []
    if len(requests) != workload["batch"]:
        raise ValueError(
            f"expected {workload['batch']} requests, got {len(requests)}"
        )
    for record in requests:
        tokens = record.get("output_token_ids")
        if not isinstance(tokens, list):
            raise ValueError(
                f"request {record.get('index')} has no output token ids"
            )
        if len(tokens) != workload["output_len"]:
            raise ValueError(
                f"request {record.get('index')} produced {len(tokens)} "
                f"tokens, expected {workload['output_len']}"
            )


def run_one(
    spec: RunSpec,
    workload_path: Path,
    out_path: Path,
    repo_root: Path,
    args: argparse.Namespace,
    interpreter_by_side: dict[str, str],
) -> dict[str, Any]:
    interpreter = interpreter_by_side[spec.side]
    runner = repo_root / DEFAULT_RUNNER
    command = build_side_command(
        interpreter, runner, workload_path, out_path, args, spec.side
    )
    record: dict[str, Any] = {
        "order_index": spec.order_index,
        "repeat_index": spec.repeat_index,
        "case_id": spec.case.case_id,
        "side": spec.side,
        "command": command,
        "out_path": str(out_path),
        "returncode": None,
        "ok": False,
        "validation_error": None,
        "stdout_tail": None,
        "stderr_tail": None,
        "wall_time_s": None,
        "payload": None,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    started = time.perf_counter()
    result = subprocess.run(
        command,
        capture_output=True,
        text=True,
        cwd=str(repo_root),
        env=env,
        timeout=args.timeout_s,
    )
    record["wall_time_s"] = time.perf_counter() - started
    record["returncode"] = result.returncode
    record["stdout_tail"] = result.stdout[-4000:]
    record["stderr_tail"] = result.stderr[-4000:]
    if result.returncode != 0:
        record["validation_error"] = (
            f"runner exited with returncode {result.returncode}"
        )
        return record
    try:
        payload = json.loads(out_path.read_text(encoding="utf-8"))
        workload = json.loads(workload_path.read_text(encoding="utf-8"))
        validate_payload(workload, payload, spec.side)
    except Exception as exc:
        record["validation_error"] = str(exc)
        return record
    record["ok"] = True
    record["payload"] = payload
    return record


def metric_value(payload: dict[str, Any], metric: str) -> float | None:
    engine = payload.get("engine") or {}
    latency = payload.get("latency") or {}
    totals = payload.get("totals") or {}
    memory = payload.get("memory") or {}
    sources = {
        "load_s": engine,
        "ttft_p50_s": latency,
        "ttft_p90_s": latency,
        "tpot_p50_s": latency,
        "output_tokens_per_s": totals,
        "torch_max_allocated_bytes": memory,
    }
    return sources[metric].get(metric)


def aggregate_side(
    runs: list[dict[str, Any]],
    repeats: int,
) -> dict[str, Any]:
    by_repeat = {run["repeat_index"]: run for run in runs if run.get("ok")}
    summary: dict[str, Any] = {
        "ok_runs": len(by_repeat),
        "failed_runs": len(runs) - len(by_repeat),
        "metrics": {},
    }
    for metric in AGGREGATED_METRICS:
        values = [
            (
                metric_value(by_repeat[index]["payload"], metric)
                if index in by_repeat
                else None
            )
            for index in range(repeats)
        ]
        present = [value for value in values if value is not None]
        if not present:
            continue
        median = statistics.median(present)
        summary["metrics"][metric] = {
            "values_by_repeat": values,
            "median": median,
            "min": min(present),
            "max": max(present),
        }
    return summary


def compare_sides(
    mini_summary: dict[str, Any],
    vllm_summary: dict[str, Any],
) -> dict[str, Any]:
    """mini/vllm ratios; <1 means mini-vLLM is better for every metric
    except output_tokens_per_s where >1 means mini-vLLM wins."""
    ratios: dict[str, float | None] = {}
    for metric in AGGREGATED_METRICS:
        mini = mini_summary["metrics"].get(metric, {}).get("median")
        vllm = vllm_summary["metrics"].get(metric, {}).get("median")
        if mini is None or vllm in (None, 0):
            ratios[metric] = None
        else:
            ratios[metric] = mini / vllm
    return {
        "ratio_definition": "mini_over_vllm",
        "lower_is_better": [
            m for m in AGGREGATED_METRICS if m != "output_tokens_per_s"
        ],
        "ratios": ratios,
    }


def token_agreement(
    mini_runs: list[dict[str, Any]],
    vllm_runs: list[dict[str, Any]],
) -> dict[str, Any]:
    mini_by_repeat = {
        run["repeat_index"]: run for run in mini_runs if run.get("ok")
    }
    vllm_by_repeat = {
        run["repeat_index"]: run for run in vllm_runs if run.get("ok")
    }
    shared = sorted(set(mini_by_repeat) & set(vllm_by_repeat))
    matching = 0
    total = 0
    per_repeat = []
    for repeat_index in shared:
        mini_requests = {
            r["index"]: r["output_token_ids"]
            for r in mini_by_repeat[repeat_index]["payload"]["requests"]
        }
        vllm_requests = {
            r["index"]: r["output_token_ids"]
            for r in vllm_by_repeat[repeat_index]["payload"]["requests"]
        }
        matched = sum(
            mini_requests.get(index) == tokens
            for index, tokens in vllm_requests.items()
        )
        request_count = len(vllm_requests)
        matching += matched
        total += request_count
        per_repeat.append({
            "repeat_index": repeat_index,
            "request_count": request_count,
            "matching_request_count": matched,
        })
    return {
        "repeat_count": len(shared),
        "request_count": total,
        "matching_request_count": matching,
        "per_repeat": per_repeat,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Fair A/B between mini-vLLM and upstream vLLM (gptq_marlin) on "
            "identical token-ID workloads with cold/warm separation."
        )
    )
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--cases", default=DEFAULT_CASES)
    parser.add_argument("--repeats", type=int, default=DEFAULT_REPEATS)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--temperature", type=float, default=DEFAULT_TEMPERATURE)
    parser.add_argument("--gpu-memory-utilization", type=float, default=DEFAULT_GPU_MEMORY_UTILIZATION)
    parser.add_argument(
        "--vllm-python", default=DEFAULT_VLLM_PYTHON,
        help="interpreter of the upstream vLLM environment",
    )
    parser.add_argument(
        "--minivllm-python", default=sys.executable,
        help="interpreter of the mini-vLLM environment",
    )
    parser.add_argument(
        "--quantization", choices=("auto", "gptq", "gptq_marlin"),
        default="gptq_marlin",
    )
    parser.add_argument(
        "--enforce-eager", dest="enforce_eager", action="store_true",
        default=False,
    )
    parser.add_argument(
        "--warmup", dest="warmup", action="store_true", default=True
    )
    parser.add_argument("--no-warmup", dest="warmup", action="store_false")
    parser.add_argument("--raw-dir", default=DEFAULT_RAW_DIR)
    parser.add_argument("--json-out", default=DEFAULT_JSON_OUT)
    parser.add_argument("--timeout-s", type=int, default=DEFAULT_TIMEOUT_S)
    parser.add_argument("--dry-run", action="store_true")
    return parser


def git_state(repo_root: Path) -> dict[str, Any]:
    def run_git(*args: str) -> str | None:
        try:
            result = subprocess.run(
                ["git", *args],
                capture_output=True,
                text=True,
                check=True,
                cwd=str(repo_root),
            )
            return result.stdout.strip()
        except Exception:
            return None

    return {
        "git_commit": run_git("rev-parse", "HEAD"),
        "git_dirty": bool(run_git("status", "--porcelain")),
    }


def print_case(case: dict[str, Any]) -> None:
    print(f"\nCase {case['case_id']}")
    headers = ["side", "load_s", "ttft_p50", "tpot_p50", "out tok/s", "ok"]
    print(" | ".join(f"{h:>14}" for h in headers))
    for side in SIDES:
        summary = case["summaries"][side]
        metrics = summary["metrics"]
        row = [
            side,
            metrics.get("load_s", {}).get("median"),
            metrics.get("ttft_p50_s", {}).get("median"),
            metrics.get("tpot_p50_s", {}).get("median"),
            metrics.get("output_tokens_per_s", {}).get("median"),
            f"{summary['ok_runs']}/{summary['ok_runs'] + summary['failed_runs']}",
        ]
        print(" | ".join(f"{fmt(value):>14}" for value in row))
    ratios = case["comparison"]["ratios"]
    print(
        f"  mini/vllm: ttft_p50={fmt(ratios.get('ttft_p50_s'))} "
        f"tpot_p50={fmt(ratios.get('tpot_p50_s'))} "
        f"out_tok/s={fmt(ratios.get('output_tokens_per_s'))} "
        f"load={fmt(ratios.get('load_s'))}"
    )
    agreement = case["token_agreement"]
    print(
        f"  token agreement: {agreement['matching_request_count']}/"
        f"{agreement['request_count']}"
    )


def main() -> None:
    args = build_parser().parse_args()
    repo_root = Path(__file__).resolve().parent
    cases = parse_case_spec(args.cases)
    plan = build_run_plan(cases, args.repeats)
    raw_dir = repo_root / args.raw_dir if not Path(args.raw_dir).is_absolute() \
        else Path(args.raw_dir)

    if args.dry_run:
        print(f"{len(plan)} runs = {len(cases)} cases x {len(SIDES)} sides x "
              f"{args.repeats} repeats")
        for spec in plan:
            print(f"{spec.order_index:4d} {spec.case.case_id}/{spec.side}"
                  f"_r{spec.repeat_index}")
        return

    if not Path(args.minivllm_python).exists():
        raise SystemExit(f"mini-vLLM interpreter not found: {args.minivllm_python}")
    if not Path(args.vllm_python).exists():
        raise SystemExit(f"upstream vLLM interpreter not found: {args.vllm_python}")

    import torch

    if not torch.cuda.is_available():
        raise SystemExit(
            "this benchmark runs real GPU workloads but CUDA is not "
            "available; refusing to report fabricated results"
        )
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=True)
    workloads: dict[str, dict[str, Any]] = {}
    for case in cases:
        workload = build_workload(case, TEXT_PROMPTS, tokenizer)
        workloads[case.case_id] = workload
        workload_path = raw_dir / case.case_id / "workload.json"
        workload_path.parent.mkdir(parents=True, exist_ok=True)
        workload_path.write_text(
            json.dumps(workload, indent=2), encoding="utf-8"
        )

    interpreter_by_side = {
        "minivllm": args.minivllm_python,
        "vllm": args.vllm_python,
    }
    records: list[dict[str, Any]] = []
    for spec in plan:
        workload_path, out_path = run_paths(raw_dir, spec)
        print(
            f"[{spec.order_index + 1}/{len(plan)}] "
            f"{spec.case.case_id}/{spec.side}_r{spec.repeat_index}",
            flush=True,
        )
        record = run_one(
            spec, workload_path, out_path, repo_root, args, interpreter_by_side
        )
        records.append(record)
        if not record["ok"]:
            print(f"  FAILED: {record['validation_error']}", flush=True)

    cases_output = []
    for case in cases:
        case_runs = [r for r in records if r["case_id"] == case.case_id]
        summaries = {
            side: aggregate_side(
                [r for r in case_runs if r["side"] == side], args.repeats
            )
            for side in SIDES
        }
        cases_output.append({
            "case_id": case.case_id,
            "batch": case.batch,
            "prompt_len": case.prompt_len,
            "output_len": case.output_len,
            "derived_limits": {
                "max_model_len": case.max_model_len,
                "max_num_batched_tokens": case.max_num_batched_tokens,
            },
            "runs": [
                {k: v for k, v in record.items() if k != "payload"}
                for record in case_runs
            ],
            "summaries": summaries,
            "comparison": compare_sides(
                summaries["minivllm"], summaries["vllm"]
            ),
            "token_agreement": token_agreement(
                [r for r in case_runs if r["side"] == "minivllm"],
                [r for r in case_runs if r["side"] == "vllm"],
            ),
            "attribution": {
                side: {
                    key: [
                        (record["payload"] or {}).get("attribution", {}).get(key)
                        for record in case_runs
                        if record["side"] == side
                    ]
                    for key in ("model_forward_time_s", "scheduler_time_s")
                }
                for side in SIDES
            },
        })

    all_runs_ok = all(r["ok"] for r in records)
    output = {
        "benchmark_kind": "qwen3_moe_vs_upstream_vllm_ab",
        "schema_version": 1,
        "source_handoff": "docs/qwen3_moe_cutlass_handoff.md#P0.2",
        **git_state(repo_root),
        "workload_common": {
            "model": args.model,
            "seed": args.seed,
            "temperature": args.temperature,
            "gpu_memory_utilization": args.gpu_memory_utilization,
            "enforce_eager": args.enforce_eager,
            "warmup": args.warmup,
            "repeats": args.repeats,
            "sampling": "near-greedy, ignore_eos, fixed max_tokens",
            "prompt_source": "fixed TEXT_PROMPTS cycled per request",
            "side_order": "alternates by (repeat + case) parity",
            "minivllm_python": args.minivllm_python,
            "vllm_python": args.vllm_python,
            "vllm_quantization": args.quantization,
            "raw_dir": str(raw_dir),
        },
        "cases": cases_output,
        "all_runs_ok": all_runs_ok,
    }
    for case in cases_output:
        print_case(case)
    print(f"\nall_runs_ok: {all_runs_ok}")
    json_out = repo_root / args.json_out if not Path(args.json_out).is_absolute() \
        else Path(args.json_out)
    json_out.parent.mkdir(parents=True, exist_ok=True)
    json_out.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(f"summary written to {json_out}")
    if not all_runs_ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
