#!/usr/bin/env python
"""Run a fixed semantic suite for Qwen3-MoE dense-W4A16 accuracy."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = Path("/opt/models/Qwen3-30B-A3B-GPTQ-Int4")
DEFAULT_MANIFEST = (
    ROOT
    / "benchmarks"
    / "quality_prompts"
    / "qwen3_moe_dense_accuracy.json"
)
DIAGNOSTIC = ROOT / "scripts" / "diagnose_qwen3_moe_dense_accumulation.py"


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=(
            "Run isolated dense-W4A16 layer-accumulation diagnostics over "
            "a fixed semantic prompt manifest."
        )
    )
    parser.add_argument("model_dir", type=Path, nargs="?", default=DEFAULT_MODEL)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument(
        "--case",
        action="append",
        dest="case_names",
        help="Run only the named case; repeat to select multiple cases.",
    )
    parser.add_argument("--device-index", type=int, default=0)
    parser.add_argument("--seed", type=int, default=20260923)
    parser.add_argument("--rtol", type=float, default=2e-2)
    parser.add_argument("--atol", type=float, default=2e-2)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument(
        "--candidate-backend",
        choices=("cutlass", "grouped", "auto"),
        default="cutlass",
    )
    parser.add_argument(
        "--min-local-route-set-overlap",
        type=float,
        default=0.999,
    )
    parser.add_argument(
        "--max-local-block-relative-l2-error",
        type=float,
        default=5e-3,
    )
    parser.add_argument(
        "--max-final-logits-relative-l2-error",
        type=float,
        default=8e-2,
    )
    parser.add_argument(
        "--max-aggregate-nll-delta",
        type=float,
        default=1e-2,
    )
    parser.add_argument(
        "--max-case-perplexity-ratio",
        type=float,
        default=1.05,
    )
    parser.add_argument("--raw-dir", type=Path)
    parser.add_argument("--json-out", type=Path)
    return parser.parse_args(argv)


def load_manifest(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("schema_version") != 1:
        raise ValueError("prompt manifest schema_version must be 1")
    cases = payload.get("cases")
    if not isinstance(cases, list) or not cases:
        raise ValueError("prompt manifest cases must be a non-empty list")
    names = []
    for case in cases:
        if not isinstance(case, dict):
            raise ValueError("each prompt case must be an object")
        name = case.get("case_name")
        prompt = case.get("prompt")
        if not isinstance(name, str) or not name:
            raise ValueError("each prompt case needs a non-empty case_name")
        if not isinstance(prompt, str) or not prompt:
            raise ValueError(f"prompt case {name} needs a non-empty prompt")
        names.append(name)
    if len(set(names)) != len(names):
        raise ValueError("prompt case names must be unique")
    return payload


def select_cases(
    manifest: dict[str, Any],
    selected_names: list[str] | None,
) -> list[dict[str, Any]]:
    cases = manifest["cases"]
    if not selected_names:
        return cases
    by_name = {case["case_name"]: case for case in cases}
    missing = [name for name in selected_names if name not in by_name]
    if missing:
        raise ValueError(
            "unknown prompt case(s): " + ", ".join(sorted(set(missing)))
        )
    return [by_name[name] for name in selected_names]


def diagnostic_command(
    args: argparse.Namespace,
    case: dict[str, Any],
    json_out: Path,
) -> list[str]:
    return [
        sys.executable,
        str(DIAGNOSTIC),
        str(args.model_dir),
        "--prompt",
        case["prompt"],
        "--continuation",
        "--candidate-backend",
        args.candidate_backend,
        "--device-index",
        str(args.device_index),
        "--seed",
        str(args.seed),
        "--rtol",
        str(args.rtol),
        "--atol",
        str(args.atol),
        "--top-k",
        str(args.top_k),
        "--min-local-route-set-overlap",
        str(args.min_local_route_set_overlap),
        "--max-local-block-relative-l2-error",
        str(args.max_local_block_relative_l2_error),
        "--max-final-logits-relative-l2-error",
        str(args.max_final_logits_relative_l2_error),
        "--json-out",
        str(json_out),
    ]


def run_case(
    args: argparse.Namespace,
    case: dict[str, Any],
    json_out: Path,
) -> dict[str, Any]:
    print(f"running semantic accuracy case: {case['case_name']}", flush=True)
    completed = subprocess.run(
        diagnostic_command(args, case, json_out),
        cwd=ROOT,
        text=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    if completed.returncode not in (0, 1):
        if completed.stderr:
            print(completed.stderr, file=sys.stderr)
        raise RuntimeError(
            f"case {case['case_name']} failed with exit code "
            f"{completed.returncode}"
        )
    if not json_out.is_file():
        raise RuntimeError(
            f"case {case['case_name']} did not produce JSON output"
        )
    payload = json.loads(json_out.read_text(encoding="utf-8"))
    if bool(payload["passed"]) != (completed.returncode == 0):
        raise RuntimeError(
            f"case {case['case_name']} exit code disagrees with payload"
        )
    return payload


def summarize_case(
    case: dict[str, Any],
    result: dict[str, Any],
) -> dict[str, Any]:
    return {
        "case_name": case["case_name"],
        "category": case.get("category"),
        "language": case.get("language"),
        "prompt_sha256": hashlib.sha256(
            case["prompt"].encode("utf-8")
        ).hexdigest(),
        "prompt_token_count": result["prompt_token_count"],
        "passed": result["passed"],
        "correctness_gate": result["correctness_gate"],
        "teacher_forced": result["teacher_forced"],
        "final_top1_equal": result["final_logits"]["top1_equal"],
        "summary": result["summary"],
    }


def aggregate_cases(cases: list[dict[str, Any]]) -> dict[str, Any]:
    if not cases:
        raise ValueError("cannot aggregate an empty case list")
    teacher_forced_tokens = sum(
        case["teacher_forced"]["target_token_count"] for case in cases
    )
    reference_nll_sum = sum(
        case["teacher_forced"]["reference_mean_nll"]
        * case["teacher_forced"]["target_token_count"]
        for case in cases
    )
    candidate_nll_sum = sum(
        case["teacher_forced"]["candidate_mean_nll"]
        * case["teacher_forced"]["target_token_count"]
        for case in cases
    )
    reference_mean_nll = reference_nll_sum / teacher_forced_tokens
    candidate_mean_nll = candidate_nll_sum / teacher_forced_tokens
    return {
        "case_count": len(cases),
        "passed_case_count": sum(case["passed"] for case in cases),
        "all_cases_passed": all(case["passed"] for case in cases),
        "final_top1_match_count": sum(
            case["final_top1_equal"] for case in cases
        ),
        "minimum_local_route_set_overlap": min(
            case["correctness_gate"]["criteria"][
                "local_route_set_overlap"
            ]["observed"]
            for case in cases
        ),
        "worst_local_block_relative_l2_error": max(
            case["correctness_gate"]["criteria"][
                "worst_local_block_relative_l2_error"
            ]["observed"]
            for case in cases
        ),
        "worst_final_logits_relative_l2_error": max(
            case["correctness_gate"]["criteria"][
                "final_logits_relative_l2_error"
            ]["observed"]
            for case in cases
        ),
        "teacher_forced_target_token_count": teacher_forced_tokens,
        "reference_mean_nll": reference_mean_nll,
        "candidate_mean_nll": candidate_mean_nll,
        "candidate_minus_reference_mean_nll": (
            candidate_mean_nll - reference_mean_nll
        ),
        "candidate_over_reference_perplexity": math.exp(
            candidate_mean_nll - reference_mean_nll
        ),
        "worst_mean_abs_token_nll_delta": max(
            case["teacher_forced"]["mean_abs_token_nll_delta"]
            for case in cases
        ),
        "worst_max_abs_token_nll_delta": max(
            case["teacher_forced"]["max_abs_token_nll_delta"]
            for case in cases
        ),
    }


def evaluate_suite_gate(
    cases: list[dict[str, Any]],
    aggregate: dict[str, Any],
    *,
    min_local_route_set_overlap: float,
    max_local_block_relative_l2_error: float,
    max_aggregate_nll_delta: float,
    max_case_perplexity_ratio: float,
) -> dict[str, Any]:
    all_finite = all(
        case["correctness_gate"]["criteria"]["all_finite"]["observed"]
        for case in cases
    )
    worst_case_perplexity_ratio = max(
        case["teacher_forced"]["candidate_over_reference_perplexity"]
        for case in cases
    )
    criteria = {
        "all_finite": {
            "observed": all_finite,
            "required": True,
            "passed": all_finite,
        },
        "minimum_local_route_set_overlap": {
            "observed": aggregate["minimum_local_route_set_overlap"],
            "minimum": min_local_route_set_overlap,
            "passed": (
                aggregate["minimum_local_route_set_overlap"]
                >= min_local_route_set_overlap
            ),
        },
        "worst_local_block_relative_l2_error": {
            "observed": aggregate[
                "worst_local_block_relative_l2_error"
            ],
            "maximum": max_local_block_relative_l2_error,
            "passed": (
                aggregate["worst_local_block_relative_l2_error"]
                <= max_local_block_relative_l2_error
            ),
        },
        "aggregate_candidate_minus_reference_mean_nll": {
            "observed": aggregate[
                "candidate_minus_reference_mean_nll"
            ],
            "maximum": max_aggregate_nll_delta,
            "passed": (
                aggregate["candidate_minus_reference_mean_nll"]
                <= max_aggregate_nll_delta
            ),
        },
        "worst_case_candidate_over_reference_perplexity": {
            "observed": worst_case_perplexity_ratio,
            "maximum": max_case_perplexity_ratio,
            "passed": (
                worst_case_perplexity_ratio
                <= max_case_perplexity_ratio
            ),
        },
    }
    return {
        "policy": (
            "Gate same-input local kernel stability for every case and "
            "teacher-forced quality over the fixed suite. Per-case final "
            "logit L2 and exact top-1 remain diagnostic-only."
        ),
        "criteria": criteria,
        "legacy_pointwise_gate_passed_count": sum(
            case["passed"] for case in cases
        ),
        "final_top1_match_count_diagnostic": aggregate[
            "final_top1_match_count"
        ],
        "worst_final_logits_relative_l2_error_diagnostic": aggregate[
            "worst_final_logits_relative_l2_error"
        ],
        "passed": all(
            criterion["passed"] for criterion in criteria.values()
        ),
    }


def main(argv=None):
    args = parse_args(argv)
    try:
        if not args.model_dir.is_dir():
            raise ValueError(f"model directory not found: {args.model_dir}")
        if not args.manifest.is_file():
            raise ValueError(f"prompt manifest not found: {args.manifest}")
        manifest = load_manifest(args.manifest)
        selected_cases = select_cases(manifest, args.case_names)
        if args.raw_dir is not None:
            args.raw_dir.mkdir(parents=True, exist_ok=True)
            raw_root_context = None
            raw_root = args.raw_dir
        else:
            raw_root_context = tempfile.TemporaryDirectory(
                prefix="qwen3-moe-dense-accuracy-"
            )
            raw_root = Path(raw_root_context.name)

        try:
            case_summaries = []
            for case in selected_cases:
                result = run_case(
                    args,
                    case,
                    raw_root / f"{case['case_name']}.json",
                )
                case_summaries.append(summarize_case(case, result))
        finally:
            if raw_root_context is not None:
                raw_root_context.cleanup()

        aggregate = aggregate_cases(case_summaries)
        suite_gate = evaluate_suite_gate(
            case_summaries,
            aggregate,
            min_local_route_set_overlap=(
                args.min_local_route_set_overlap
            ),
            max_local_block_relative_l2_error=(
                args.max_local_block_relative_l2_error
            ),
            max_aggregate_nll_delta=args.max_aggregate_nll_delta,
            max_case_perplexity_ratio=(
                args.max_case_perplexity_ratio
            ),
        )
    except (
        json.JSONDecodeError,
        OSError,
        RuntimeError,
        TypeError,
        ValueError,
    ) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2

    payload = {
        "schema_version": 1,
        "evaluation": "qwen3_moe_dense_w4a16_semantic_accuracy",
        "model_dir": str(args.model_dir),
        "manifest": str(args.manifest),
        "manifest_suite": manifest.get("suite"),
        "seed": args.seed,
        "candidate_backend": args.candidate_backend,
        "thresholds": {
            "min_local_route_set_overlap": (
                args.min_local_route_set_overlap
            ),
            "max_local_block_relative_l2_error": (
                args.max_local_block_relative_l2_error
            ),
            "max_final_logits_relative_l2_error": (
                args.max_final_logits_relative_l2_error
            ),
            "max_aggregate_nll_delta": args.max_aggregate_nll_delta,
            "max_case_perplexity_ratio": (
                args.max_case_perplexity_ratio
            ),
        },
        "cases": case_summaries,
        "aggregate": aggregate,
        "suite_gate": suite_gate,
        "passed": suite_gate["passed"],
    }
    serialized = json.dumps(payload, indent=2, sort_keys=True)
    print(serialized)
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(serialized + "\n", encoding="utf-8")
    return 0 if payload["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
