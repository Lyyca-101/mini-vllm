"""Sweep dense W4A16 quant GEMM backends over a Qwen3-MoE shape matrix.

This is the P0.1 harness from docs/qwen3_moe_cutlass_handoff.md. Each case
combines a (batch, prompt, output) workload with each dense backend profile
(triton / cutlass / auto) and runs bench.py in a fresh process. Profile order
rotates with a Latin-square schedule across repeats, raw bench payloads are
kept on disk, per-case medians and paired speedups are aggregated, and the
handoff acceptance gates are evaluated against the aggregated medians.

Everything except main() is pure so the case matrix, rotation, aggregation,
comparison, token agreement, and gate logic can be unit tested without a GPU.
"""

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

from bench import fmt
from nanovllm.models.qwen3_moe_cutlass import select_auto_quant_gemm_backend


DEFAULT_QWEN3_MOE_GPTQ = "/opt/models/Qwen3-30B-A3B-GPTQ-Int4"
DEFAULT_PROFILES = ("triton", "cutlass", "auto")
DEFAULT_BATCHES = (1, 4, 16)
DEFAULT_PROMPTS = (128, 512)
DEFAULT_OUTPUT = 16
DEFAULT_EXTENDED_CASES = ((1, 2048, 64), (4, 2048, 64))
DEFAULT_REPEATS = 3
DEFAULT_SEED = 20260920
DEFAULT_TEMPERATURE = 1e-5
DEFAULT_GPU_MEMORY_UTILIZATION = 0.5
DEFAULT_RAW_DIR = "docs/kernel_notes/results/w4a16_auto_sweep_raw"
DEFAULT_JSON_OUT = "docs/kernel_notes/results/w4a16_auto_sweep.json"
MODEL_SLACK_TOKENS = 64
GATE_REGRESSION_LIMIT = 1.05
GATE_THROUGHPUT_FLOOR = 1.0 / GATE_REGRESSION_LIMIT

# Latency-like metrics report speedup as baseline/candidate; throughput-like
# metrics report candidate/baseline, matching the archived
# qwen3_moe_w4a16_auto_ab_a800.json schema so results stay comparable.
THROUGHPUT_METRICS = frozenset({
    "output_tokens_per_s",
    "total_tokens_per_s",
})
EXTRACTED_METRICS = (
    "ttft_p50_s",
    "ttft_p90_s",
    "tpot_p50_s",
    "tpot_p90_s",
    "decode_step_time_p50_s",
    "decode_step_time_p90_s",
    "prefill_only_wall_time_s",
    "decode_only_wall_time_s",
    "output_tokens_per_s",
    "total_tokens_per_s",
    "cuda_max_allocated_bytes",
    "cuda_max_reserved_bytes",
)

# Dense attention projections exercised by the auto policy. The (K, N) values
# mirror AUTO_CUTLASS_MIN_M in nanovllm/models/qwen3_moe_cutlass.py.
PROJECTION_SHAPES = (
    ("q_proj", 2048, 4096),
    ("kv_proj", 2048, 512),
    ("o_proj", 4096, 2048),
)


@dataclass(frozen=True)
class SweepCase:
    batch: int
    input_len: int
    output_len: int

    @property
    def case_id(self) -> str:
        return f"b{self.batch}_p{self.input_len}_o{self.output_len}"

    @property
    def max_model_len(self) -> int:
        return self.input_len + self.output_len + MODEL_SLACK_TOKENS

    @property
    def max_num_batched_tokens(self) -> int:
        return self.batch * self.input_len

    @property
    def engine_max_num_seqs(self) -> int:
        return self.batch

    def expected_auto_routing(self) -> dict[str, dict[str, str]]:
        """Static preview of which backend auto picks for this case's GEMM M.

        Prefill M is the one-shot extend token count; decode M is the batch
        size once every request has finished its prompt.
        """
        routing = {}
        for phase, m in (
            ("prefill", self.max_num_batched_tokens),
            ("decode", self.batch),
        ):
            routing[phase] = {
                name: select_auto_quant_gemm_backend(m, k, n)
                for name, k, n in PROJECTION_SHAPES
            }
        return routing


@dataclass(frozen=True)
class RunSpec:
    order_index: int
    repeat_index: int
    case_index: int
    case: SweepCase
    profile: str
    profile_position: int

    @property
    def run_id(self) -> str:
        return f"{self.case.case_id}/{self.profile}_r{self.repeat_index}"


@dataclass(frozen=True)
class CommonArgs:
    model: str
    seed: int
    temperature: float
    gpu_memory_utilization: float
    decode_attention_backend: str
    kv_cache_write_backend: str
    rms_norm_backend: str
    qk_norm_rope_backend: str


def parse_int_list(value: str, field: str) -> tuple[int, ...]:
    values = []
    for part in value.split(","):
        part = part.strip()
        if not part:
            continue
        try:
            parsed = int(part)
        except ValueError as exc:
            raise ValueError(f"{field} entries must be integers: {value!r}") from exc
        if parsed <= 0:
            raise ValueError(f"{field} entries must be positive: {value!r}")
        values.append(parsed)
    if not values:
        raise ValueError(f"at least one {field} entry is required")
    return tuple(values)


def build_cases(
    batches: tuple[int, ...],
    prompts: tuple[int, ...],
    output_len: int,
    include_extended: bool,
    extended_cases: tuple[tuple[int, int, int], ...] = DEFAULT_EXTENDED_CASES,
) -> list[SweepCase]:
    if output_len < 2:
        raise ValueError("output_len must be >= 2 so per-request TPOT exists")
    triples: list[tuple[int, int, int]] = [
        (batch, prompt, output_len)
        for batch in batches
        for prompt in prompts
    ]
    if include_extended:
        triples.extend(extended_cases)
    cases: list[SweepCase] = []
    seen: set[tuple[int, int, int]] = set()
    for triple in triples:
        if triple in seen:
            continue
        seen.add(triple)
        cases.append(SweepCase(*triple))
    return cases


def rotated_profiles(profiles: tuple[str, ...], offset: int) -> tuple[str, ...]:
    n = len(profiles)
    shift = offset % n
    return profiles[shift:] + profiles[:shift]


def build_run_plan(
    cases: list[SweepCase],
    profiles: tuple[str, ...],
    repeats: int,
) -> list[RunSpec]:
    if repeats < 1:
        raise ValueError("repeats must be >= 1")
    plan: list[RunSpec] = []
    order_index = 0
    for repeat_index in range(repeats):
        for case_index, case in enumerate(cases):
            order = rotated_profiles(profiles, repeat_index + case_index)
            for position, profile in enumerate(order):
                plan.append(RunSpec(
                    order_index=order_index,
                    repeat_index=repeat_index,
                    case_index=case_index,
                    case=case,
                    profile=profile,
                    profile_position=position,
                ))
                order_index += 1
    return plan


def profile_position_counts(
    plan: list[RunSpec],
    case_id: str,
) -> dict[str, dict[int, int]]:
    """Per-case histogram of the execution position of each profile."""
    counts: dict[str, dict[int, int]] = {}
    for spec in plan:
        if spec.case.case_id != case_id:
            continue
        counts.setdefault(spec.profile, {}).setdefault(spec.profile_position, 0)
        counts[spec.profile][spec.profile_position] += 1
    return counts


def raw_payload_path(raw_dir: Path, spec: RunSpec) -> Path:
    return raw_dir / spec.case.case_id / f"{spec.profile}_r{spec.repeat_index}.json"


def build_bench_command(
    common: CommonArgs,
    spec: RunSpec,
    json_path: Path,
    interpreter: str = sys.executable,
) -> list[str]:
    case = spec.case
    return [
        interpreter,
        "-B",
        "bench.py",
        "--model", common.model,
        "--num-seqs", str(case.batch),
        "--input-len", str(case.input_len),
        "--output-len", str(case.output_len),
        "--seed", str(common.seed),
        "--temperature", str(common.temperature),
        "--max-model-len", str(case.max_model_len),
        "--max-num-batched-tokens", str(case.max_num_batched_tokens),
        "--engine-max-num-seqs", str(case.engine_max_num_seqs),
        "--gpu-memory-utilization", str(common.gpu_memory_utilization),
        "--prompt-source", "random",
        "--decode-attention-backend", common.decode_attention_backend,
        "--kv-cache-write-backend", common.kv_cache_write_backend,
        "--rms-norm-backend", common.rms_norm_backend,
        "--qk-norm-rope-backend", common.qk_norm_rope_backend,
        "--quant-gemm-backend", spec.profile,
        "--enforce-eager",
        "--warmup",
        "--sync-step-timing",
        "--json-out", str(json_path),
    ]


def extract_metrics(payload: dict[str, Any]) -> dict[str, float | None]:
    metrics = payload["metrics"]
    phase = metrics["phase_stats"]
    ttft = metrics["ttft"]
    tpot = metrics["tpot"]
    throughput = metrics["throughput"]
    memory = metrics["memory"]
    return {
        "ttft_p50_s": ttft["ttft_p50_s"],
        "ttft_p90_s": ttft["ttft_p90_s"],
        "tpot_p50_s": tpot["tpot_p50_s"],
        "tpot_p90_s": tpot["tpot_p90_s"],
        "decode_step_time_p50_s": phase["single_step_time_p50_s"],
        "decode_step_time_p90_s": phase["single_step_time_p90_s"],
        "prefill_only_wall_time_s": phase["extend_only_wall_time_s"],
        "decode_only_wall_time_s": phase["single_only_wall_time_s"],
        "output_tokens_per_s": throughput["output_tokens_per_s"],
        "total_tokens_per_s": throughput["total_tokens_per_s"],
        "cuda_max_allocated_bytes": memory["cuda_max_allocated_bytes"],
        "cuda_max_reserved_bytes": memory["cuda_max_reserved_bytes"],
    }


def validate_payload(
    spec: RunSpec,
    common: CommonArgs,
    payload: dict[str, Any],
) -> None:
    case = spec.case
    config = payload["config"]
    expected_effective = {
        "decode_attention_backend_effective": common.decode_attention_backend,
        "kv_cache_write_backend_effective": common.kv_cache_write_backend,
        "rms_norm_backend_effective": common.rms_norm_backend,
        "qk_norm_rope_backend_effective": common.qk_norm_rope_backend,
        "quant_gemm_backend_effective": spec.profile,
    }
    for key, expected in expected_effective.items():
        if config.get(key) != expected:
            raise ValueError(
                f"{key} is {config.get(key)!r}, expected {expected!r}"
            )
    if config.get("enforce_eager") is not True:
        raise ValueError("run was not executed with enforce_eager")
    workload = payload["workload"]
    if workload["request_count"] != case.batch:
        raise ValueError(
            f"request_count is {workload['request_count']}, "
            f"expected {case.batch}"
        )
    if workload["input_tokens_total"] != case.batch * case.input_len:
        raise ValueError(
            f"input_tokens_total is {workload['input_tokens_total']}, "
            f"expected {case.batch * case.input_len}"
        )
    if workload["output_tokens_total"] != case.batch * case.output_len:
        raise ValueError(
            f"output_tokens_total is {workload['output_tokens_total']}, "
            f"expected {case.batch * case.output_len}"
        )
    for request in payload["requests"]:
        if request["finish_reason"] != "length":
            raise ValueError(
                f"request {request['request_id']} finished with "
                f"{request['finish_reason']!r}, expected 'length'"
            )
    execution = payload["metrics"]["execution"]
    if execution["graph_replay_decode_tokens"] != 0:
        raise ValueError("graph replay observed under enforce_eager")
    scheduler = payload["metrics"]["scheduler"]
    if execution["model_forward_count"] != scheduler["total_steps"]:
        raise ValueError(
            "model_forward_count "
            f"{execution['model_forward_count']} != total_steps "
            f"{scheduler['total_steps']}"
        )


def run_one(
    spec: RunSpec,
    common: CommonArgs,
    raw_dir: Path,
    repo_root: Path,
    resume: bool,
    overwrite: bool,
    interpreter: str = sys.executable,
) -> dict[str, Any]:
    json_path = raw_payload_path(raw_dir, spec)
    command = build_bench_command(common, spec, json_path, interpreter)
    record: dict[str, Any] = {
        "order_index": spec.order_index,
        "repeat_index": spec.repeat_index,
        "case_id": spec.case.case_id,
        "profile": spec.profile,
        "command": command,
        "raw_path": str(json_path),
        "returncode": None,
        "ok": False,
        "resumed_from_existing": False,
        "validation_error": None,
        "stdout_tail": None,
        "stderr_tail": None,
        "wall_time_s": None,
        "metrics": None,
    }

    if json_path.exists() and not overwrite:
        if not resume:
            record["validation_error"] = (
                f"raw payload already exists at {json_path}; pass --overwrite "
                "or --resume"
            )
            return record
        try:
            payload = json.loads(json_path.read_text(encoding="utf-8"))
            validate_payload(spec, common, payload)
        except Exception as exc:
            record["validation_error"] = (
                f"existing payload rejected for resume: {exc}"
            )
            return record
        record.update({
            "ok": True,
            "resumed_from_existing": True,
            "returncode": 0,
            "metrics": extract_metrics(payload),
        })
        return record

    json_path.parent.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    start = time.perf_counter()
    result = subprocess.run(
        command,
        capture_output=True,
        text=True,
        cwd=str(repo_root),
        env=env,
    )
    record["wall_time_s"] = time.perf_counter() - start
    record["returncode"] = result.returncode
    record["stdout_tail"] = result.stdout[-4000:]
    record["stderr_tail"] = result.stderr[-4000:]
    if result.returncode != 0:
        record["validation_error"] = (
            f"bench.py exited with returncode {result.returncode}"
        )
        return record
    try:
        payload = json.loads(json_path.read_text(encoding="utf-8"))
        validate_payload(spec, common, payload)
    except Exception as exc:
        record["validation_error"] = str(exc)
        return record
    record["ok"] = True
    record["metrics"] = extract_metrics(payload)
    return record


def summarize_metric(values: list[float | None]) -> dict[str, Any] | None:
    present = [value for value in values if value is not None]
    if not present:
        return None
    median = statistics.median(present)
    return {
        "values_by_repeat": list(values),
        "min": min(present),
        "median": median,
        "max": max(present),
        "range_over_median": (
            0.0 if median == 0 else (max(present) - min(present)) / abs(median)
        ),
    }


def make_profile_summary(
    runs: list[dict[str, Any]],
    repeats: int,
) -> dict[str, Any]:
    by_repeat = {
        run["repeat_index"]: run for run in runs if run.get("ok")
    }
    metrics: dict[str, Any] = {}
    for name in EXTRACTED_METRICS:
        values = [
            by_repeat.get(index, {}).get("metrics", {}).get(name)
            for index in range(repeats)
        ]
        summary = summarize_metric(values)
        if summary is not None:
            metrics[name] = summary
    return {
        "ok_runs": len(by_repeat),
        "failed_runs": len(runs) - len(by_repeat),
        "metrics": metrics,
    }


def compare_profiles(
    baseline_runs: list[dict[str, Any]],
    candidate_runs: list[dict[str, Any]],
    baseline_profile: str,
    candidate_profile: str,
) -> dict[str, Any]:
    def by_repeat(runs: list[dict[str, Any]]) -> dict[int, dict[str, Any]]:
        return {run["repeat_index"]: run for run in runs if run.get("ok")}

    baseline_by_repeat = by_repeat(baseline_runs)
    candidate_by_repeat = by_repeat(candidate_runs)
    shared_repeats = sorted(
        set(baseline_by_repeat) & set(candidate_by_repeat)
    )
    repeat_span = range(max(
        list(baseline_by_repeat) + list(candidate_by_repeat) + [-1],
    ) + 1)

    median_speedups: dict[str, float | None] = {}
    candidate_over_baseline: dict[str, float | None] = {}
    paired_speedups: dict[str, Any] = {}
    for name in EXTRACTED_METRICS:
        raw_ratios: list[float | None] = []
        speedups: list[float] = []
        for index in repeat_span:
            base = baseline_by_repeat.get(index, {}).get("metrics", {}).get(name)
            cand = candidate_by_repeat.get(index, {}).get("metrics", {}).get(name)
            if base is None or cand is None or base == 0 or cand == 0:
                raw_ratios.append(None)
                continue
            raw_ratios.append(cand / base)
            # Speedups align with the archived A/B schema: >1 means the
            # candidate is better for both latency and throughput metrics.
            if name in THROUGHPUT_METRICS:
                speedups.append(cand / base)
            else:
                speedups.append(base / cand)
        present_ratios = [value for value in raw_ratios if value is not None]
        median_speedups[name] = (
            statistics.median(speedups) if speedups else None
        )
        candidate_over_baseline[name] = (
            statistics.median(present_ratios) if present_ratios else None
        )
        summary = summarize_metric(raw_ratios)
        if summary is None:
            summary = {
                "min": None,
                "median": None,
                "max": None,
                "range_over_median": None,
            }
        summary["values_by_repeat"] = raw_ratios
        paired_speedups[name] = summary
    return {
        "baseline_profile": baseline_profile,
        "candidate_profile": candidate_profile,
        "speedup_direction": {
            "latency_metrics": "baseline_over_candidate",
            "throughput_metrics": "candidate_over_baseline",
        },
        "median_speedups": median_speedups,
        "candidate_over_baseline_median": candidate_over_baseline,
        "paired_speedups": paired_speedups,
        "shared_repeat_count": len(shared_repeats),
    }


def load_raw_payload(run: dict[str, Any]) -> dict[str, Any]:
    return json.loads(Path(run["raw_path"]).read_text(encoding="utf-8"))


def completion_token_agreement(
    baseline_runs: list[dict[str, Any]],
    candidate_runs: list[dict[str, Any]],
) -> dict[str, Any]:
    def by_repeat(runs: list[dict[str, Any]]) -> dict[int, dict[str, Any]]:
        return {run["repeat_index"]: run for run in runs if run.get("ok")}

    baseline_by_repeat = by_repeat(baseline_runs)
    candidate_by_repeat = by_repeat(candidate_runs)
    shared_repeats = sorted(
        set(baseline_by_repeat) & set(candidate_by_repeat)
    )
    per_repeat = []
    matching_requests = 0
    total_requests = 0
    exact_repeats = 0
    for index in shared_repeats:
        base_payload = load_raw_payload(baseline_by_repeat[index])
        cand_payload = load_raw_payload(candidate_by_repeat[index])
        base_tokens = {
            request["workload_index"]: request["completion_token_ids"]
            for request in base_payload["requests"]
        }
        cand_tokens = {
            request["workload_index"]: request["completion_token_ids"]
            for request in cand_payload["requests"]
        }
        matched = sum(
            base_tokens.get(workload_index) == tokens
            for workload_index, tokens in cand_tokens.items()
        )
        request_count = len(cand_tokens)
        matching_requests += matched
        total_requests += request_count
        exact = request_count > 0 and matched == request_count
        exact_repeats += int(exact)
        per_repeat.append({
            "repeat_index": index,
            "request_count": request_count,
            "matching_request_count": matched,
            "exact_equal": exact,
        })
    return {
        "repeat_count": len(shared_repeats),
        "request_count": total_requests,
        "matching_request_count": matching_requests,
        "exact_equal_repeat_count": exact_repeats,
        "per_repeat": per_repeat,
    }


def gate_result(ratio: float | None, threshold: float, lower_bound: bool) -> dict[str, Any]:
    if ratio is None:
        return {
            "ratio": None,
            "threshold": threshold,
            "comparison": ">=" if lower_bound else "<=",
            "passed": None,
            "status": "not_evaluable",
        }
    passed = ratio >= threshold if lower_bound else ratio <= threshold
    return {
        "ratio": ratio,
        "threshold": threshold,
        "comparison": ">=" if lower_bound else "<=",
        "passed": passed,
        "status": "pass" if passed else "fail",
    }


def evaluate_case_gates(
    profile_summaries: dict[str, dict[str, Any]],
    profiles: tuple[str, ...],
) -> dict[str, Any]:
    def median_of(profile: str, metric: str) -> float | None:
        summary = profile_summaries.get(profile, {}).get("metrics", {}).get(metric)
        return None if summary is None else summary["median"]

    def best_prefill_median(metric: str) -> float | None:
        values = [
            median_of(profile, metric)
            for profile in profiles
            if profile != "auto"
        ]
        present = [value for value in values if value is not None]
        return min(present) if present else None

    def ratio(candidate: float | None, reference: float | None) -> float | None:
        if candidate is None or reference in (None, 0):
            return None
        return candidate / reference

    gates = {
        "auto_ttft_p50_vs_best_prefill_backend": gate_result(
            ratio(median_of("auto", "ttft_p50_s"), best_prefill_median("ttft_p50_s")),
            GATE_REGRESSION_LIMIT,
            False,
        ),
        "auto_tpot_p50_vs_triton": gate_result(
            ratio(median_of("auto", "tpot_p50_s"), median_of("triton", "tpot_p50_s")),
            GATE_REGRESSION_LIMIT,
            False,
        ),
        "auto_output_throughput_vs_triton": gate_result(
            ratio(
                median_of("auto", "output_tokens_per_s"),
                median_of("triton", "output_tokens_per_s"),
            ),
            GATE_THROUGHPUT_FLOOR,
            True,
        ),
        "informational_auto_ttft_p90_vs_best_prefill_backend": gate_result(
            ratio(median_of("auto", "ttft_p90_s"), best_prefill_median("ttft_p90_s")),
            GATE_REGRESSION_LIMIT,
            False,
        ),
    }
    # Informational gates (p90 tails) are diagnostics only and do not affect
    # the case verdict; the handoff acceptance gates are the p50 ones.
    deciding = [
        gate for name, gate in gates.items()
        if not name.startswith("informational_")
    ]
    statuses = [gate["status"] for gate in deciding]
    if any(status == "fail" for status in statuses):
        status = "fail"
    elif any(status == "not_evaluable" for status in statuses):
        status = "not_evaluable"
    else:
        status = "pass"
    return {
        "gate_thresholds": {
            "latency_regression_limit": GATE_REGRESSION_LIMIT,
            "throughput_regression_floor": GATE_THROUGHPUT_FLOOR,
        },
        "gates": gates,
        "status": status,
    }


def evaluate_class_gates(
    case_gates: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Aggregate the per-case auto/triton throughput ratios by shape class."""
    by_class: dict[str, dict[str, list[float]]] = {"by_prompt_len": {}, "by_batch": {}}
    for case_id, entry in case_gates.items():
        ratio = entry["gates"]["auto_output_throughput_vs_triton"]["ratio"]
        if ratio is None:
            continue
        parts = case_id.split("_")
        prompt_len = parts[1]
        batch = parts[0]
        by_class["by_prompt_len"].setdefault(prompt_len, []).append(ratio)
        by_class["by_batch"].setdefault(batch, []).append(ratio)
    classes = {}
    for class_kind, groups in by_class.items():
        for key, ratios in groups.items():
            classes.setdefault(class_kind, {})[key] = {
                "case_count": len(ratios),
                "median_auto_over_triton_output_tokens_per_s": statistics.median(ratios),
            }
    gate_entries = {}
    for class_kind, groups in classes.items():
        for key, summary in groups.items():
            gate_entries[f"{class_kind}:{key}"] = gate_result(
                summary["median_auto_over_triton_output_tokens_per_s"],
                GATE_THROUGHPUT_FLOOR,
                True,
            )
    status = (
        "not_evaluable" if not gate_entries
        else "fail" if any(g["status"] == "fail" for g in gate_entries.values())
        else "pass"
    )
    return {"classes": classes, "gates": gate_entries, "status": status}


def compare_pairs(
    profiles: tuple[str, ...],
) -> list[tuple[str, str]]:
    return [
        (profiles[i], profiles[j])
        for i in range(len(profiles))
        for j in range(i + 1, len(profiles))
    ]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Sweep dense W4A16 backends (triton/cutlass/auto) over a "
            "Qwen3-MoE shape matrix with rotated profile order, per-case "
            "aggregation, and handoff acceptance gates."
        ),
    )
    parser.add_argument("--model", default=DEFAULT_QWEN3_MOE_GPTQ)
    parser.add_argument("--batches", default=",".join(map(str, DEFAULT_BATCHES)))
    parser.add_argument("--prompts", default=",".join(map(str, DEFAULT_PROMPTS)))
    parser.add_argument("--outputs", type=int, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--no-extended", dest="extended", action="store_false", default=True,
        help="drop the extended (prompt=2048, output=64) cases",
    )
    parser.add_argument("--profiles", default=",".join(DEFAULT_PROFILES))
    parser.add_argument("--repeats", type=int, default=DEFAULT_REPEATS)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--temperature", type=float, default=DEFAULT_TEMPERATURE)
    parser.add_argument("--gpu-memory-utilization", type=float, default=DEFAULT_GPU_MEMORY_UTILIZATION)
    parser.add_argument("--decode-attention-backend", choices=("flash", "cutlass"), default="flash")
    parser.add_argument("--kv-cache-write-backend", choices=("triton", "cutlass"), default="cutlass")
    parser.add_argument("--rms-norm-backend", choices=("torch", "cutlass"), default="cutlass")
    parser.add_argument("--qk-norm-rope-backend", choices=("torch", "cutlass"), default="cutlass")
    parser.add_argument("--raw-dir", default=DEFAULT_RAW_DIR)
    parser.add_argument("--json-out", default=DEFAULT_JSON_OUT)
    parser.add_argument("--resume", action="store_true", help="reuse valid existing raw payloads")
    parser.add_argument("--overwrite", action="store_true", help="overwrite existing raw payloads")
    parser.add_argument("--dry-run", action="store_true", help="print the run plan and exit")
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

    commit = run_git("rev-parse", "HEAD")
    status = run_git("status", "--porcelain")
    return {"git_commit": commit, "git_dirty": bool(status)}


def device_state() -> dict[str, Any]:
    import torch

    if not torch.cuda.is_available():
        return {
            "device_name": None,
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
        }
    return {
        "device_name": torch.cuda.get_device_name(0),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
    }


def print_case_summary(case: dict[str, Any]) -> None:
    print(f"\nCase {case['case_id']} (batch={case['batch']}, "
          f"prompt={case['input_len']}, output={case['output_len']})")
    headers = ["profile", "ttft_p50_s", "tpot_p50_s", "out_tok/s", "decode_p50_s", "ok"]
    print(" | ".join(f"{h:>16}" for h in headers))
    for profile, summary in case["profile_summaries"].items():
        metrics = summary["metrics"]
        def med(name: str) -> Any:
            entry = metrics.get(name)
            return None if entry is None else entry["median"]
        row = [
            profile,
            med("ttft_p50_s"),
            med("tpot_p50_s"),
            med("output_tokens_per_s"),
            med("decode_step_time_p50_s"),
            f"{summary['ok_runs']}/{summary['ok_runs'] + summary['failed_runs']}",
        ]
        print(" | ".join(f"{fmt(value):>16}" for value in row))
    gates = case["gates"]
    for name, gate in gates["gates"].items():
        print(f"  gate {name}: ratio={fmt(gate['ratio'])} "
              f"{gate['comparison']} {gate['threshold']} -> {gate['status']}")
    print(f"  case gate status: {gates['status']}")


def write_json(path: str, data: dict[str, Any]) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(data, indent=2), encoding="utf-8")


def resolve_repo_path(repo_root: Path, path: str) -> Path:
    result = Path(path)
    if not result.is_absolute():
        result = repo_root / result
    return result


def main() -> None:
    args = build_parser().parse_args()
    repo_root = Path(__file__).resolve().parent
    batches = parse_int_list(args.batches, "batches")
    prompts = parse_int_list(args.prompts, "prompts")
    profile_names = tuple(
        part.strip() for part in args.profiles.split(",") if part.strip()
    )
    if not profile_names:
        raise SystemExit("at least one profile is required")
    for name in profile_names:
        if name not in DEFAULT_PROFILES:
            raise SystemExit(
                f"unknown profile {name!r}; expected subset of {DEFAULT_PROFILES}"
            )
    cases = build_cases(batches, prompts, args.outputs, args.extended)
    plan = build_run_plan(cases, profile_names, args.repeats)
    raw_dir = resolve_repo_path(repo_root, args.raw_dir)

    if args.dry_run:
        print(f"{len(plan)} runs = {len(cases)} cases x "
              f"{len(profile_names)} profiles x {args.repeats} repeats")
        for spec in plan:
            print(f"{spec.order_index:4d} {spec.run_id} position={spec.profile_position}")
        return

    import torch

    if not torch.cuda.is_available():
        raise SystemExit(
            "this sweep runs real GPU benchmarks but CUDA is not available; "
            "refusing to report fabricated results"
        )

    common = CommonArgs(
        model=args.model,
        seed=args.seed,
        temperature=args.temperature,
        gpu_memory_utilization=args.gpu_memory_utilization,
        decode_attention_backend=args.decode_attention_backend,
        kv_cache_write_backend=args.kv_cache_write_backend,
        rms_norm_backend=args.rms_norm_backend,
        qk_norm_rope_backend=args.qk_norm_rope_backend,
    )

    records: list[dict[str, Any]] = []
    for spec in plan:
        print(f"[{spec.order_index + 1}/{len(plan)}] {spec.run_id}", flush=True)
        record = run_one(
            spec,
            common,
            raw_dir,
            repo_root,
            resume=args.resume,
            overwrite=args.overwrite,
        )
        records.append(record)
        if not record["ok"]:
            print(f"  FAILED: {record['validation_error']}", flush=True)

    cases_output = []
    case_gates_by_id: dict[str, dict[str, Any]] = {}
    for case_index, case in enumerate(cases):
        case_runs = [r for r in records if r["case_id"] == case.case_id]
        profile_summaries = {
            profile: make_profile_summary(
                [r for r in case_runs if r["profile"] == profile],
                args.repeats,
            )
            for profile in profile_names
        }
        comparisons = {}
        for baseline, candidate in compare_pairs(profile_names):
            comparisons[f"{candidate}_vs_{baseline}"] = compare_profiles(
                [r for r in case_runs if r["profile"] == baseline],
                [r for r in case_runs if r["profile"] == candidate],
                baseline,
                candidate,
            )
        agreement = {}
        for baseline, candidate in compare_pairs(profile_names):
            agreement[f"{candidate}_vs_{baseline}"] = completion_token_agreement(
                [r for r in case_runs if r["profile"] == baseline],
                [r for r in case_runs if r["profile"] == candidate],
            )
        gates = evaluate_case_gates(profile_summaries, profile_names)
        case_gates_by_id[case.case_id] = gates
        cases_output.append({
            "case_id": case.case_id,
            "batch": case.batch,
            "input_len": case.input_len,
            "output_len": case.output_len,
            "derived_limits": {
                "max_model_len": case.max_model_len,
                "max_num_batched_tokens": case.max_num_batched_tokens,
                "engine_max_num_seqs": case.engine_max_num_seqs,
            },
            "expected_auto_routing": case.expected_auto_routing(),
            "runs": case_runs,
            "profile_summaries": profile_summaries,
            "comparisons": comparisons,
            "completion_token_agreement": agreement,
            "gates": gates,
        })

    class_gates = evaluate_class_gates(case_gates_by_id)
    all_runs_ok = all(r["ok"] for r in records)
    case_status_all_pass = all(
        g["status"] == "pass" for g in case_gates_by_id.values()
    )
    overall = {
        "all_runs_ok": all_runs_ok,
        "all_case_gates_pass": case_status_all_pass,
        "class_gates_pass": class_gates["status"] == "pass",
        "passed": (
            all_runs_ok and case_status_all_pass
            and class_gates["status"] == "pass"
        ),
    }

    output = {
        "benchmark_kind": "qwen3_moe_w4a16_auto_sweep",
        "schema_version": 2,
        "source_handoff": "docs/qwen3_moe_cutlass_handoff.md#P0.1",
        **git_state(repo_root),
        **device_state(),
        "workload_common": {
            "model": args.model,
            "seed": args.seed,
            "temperature": args.temperature,
            "gpu_memory_utilization": args.gpu_memory_utilization,
            "prompt_source": "random",
            "enforce_eager": True,
            "warmup": True,
            "sync_step_timing": True,
            "repeats": args.repeats,
            "decode_attention_backend": args.decode_attention_backend,
            "kv_cache_write_backend": args.kv_cache_write_backend,
            "rms_norm_backend": args.rms_norm_backend,
            "qk_norm_rope_backend": args.qk_norm_rope_backend,
            "profiles": list(profile_names),
            "rotation": (
                "profile order rotates by (repeat_index + case_index) modulo "
                "profile count, giving a Latin square over positions per case"
            ),
            "raw_dir": str(raw_dir),
        },
        "cases": cases_output,
        "class_gates": class_gates,
        "overall_gates": overall,
        "gate_definitions": {
            "auto_ttft_p50_vs_best_prefill_backend": (
                "median auto ttft_p50_s over best (minimum) median of the "
                "non-auto profiles must be <= 1.05"
            ),
            "auto_tpot_p50_vs_triton": (
                "median auto tpot_p50_s over median triton tpot_p50_s must "
                "be <= 1.05"
            ),
            "auto_output_throughput_vs_triton": (
                "median auto output_tokens_per_s over median triton must be "
                ">= 1/1.05 per case"
            ),
            "class_gates": (
                "median auto/triton output_tokens_per_s ratio grouped by "
                "prompt length and by batch must be >= 1/1.05 in every class"
            ),
        },
    }
    for case in cases_output:
        print_case_summary(case)
    print("\nClass gates:")
    for name, gate in class_gates["gates"].items():
        print(f"  {name}: ratio={fmt(gate['ratio'])} {gate['comparison']} "
              f"{gate['threshold']} -> {gate['status']}")
    print(f"\nOverall: {json.dumps(overall)}")
    json_out_path = resolve_repo_path(repo_root, args.json_out)
    write_json(str(json_out_path), output)
    print(f"summary written to {json_out_path}")
    if not all_runs_ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
