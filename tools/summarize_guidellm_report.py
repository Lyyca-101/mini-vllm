#!/usr/bin/env python3
"""Summarize GuideLLM benchmarks.json into Markdown and CSV tables.

This script treats benchmarks.json as the only authoritative data source. It
does not read GuideLLM's HTML output and does not recalculate benchmark
internals beyond simple request-level summary statistics.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any


PERCENTILES = (50, 90, 95, 99)

REQUEST_METRICS = (
    ("latency", "s", "request_latency"),
    ("ttft", "ms", "time_to_first_token_ms"),
    ("itl", "ms", "inter_token_latency_ms"),
    ("tpot", "ms", "time_per_output_token_ms"),
    ("output_tokens_per_s", "tok/s", "output_tokens_per_second"),
    ("total_tokens_per_s", "tok/s", "tokens_per_second"),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Summarize GuideLLM benchmarks.json by streams, including latency, "
            "TTFT, ITL, TPOT, and throughput percentiles."
        )
    )
    parser.add_argument(
        "--json",
        required=True,
        type=Path,
        help="Path to GuideLLM benchmarks.json.",
    )
    parser.add_argument(
        "--markdown-out",
        type=Path,
        help="Optional path to write a Markdown summary.",
    )
    parser.add_argument(
        "--csv-out",
        type=Path,
        help="Optional path to write a CSV summary.",
    )
    return parser.parse_args()


def load_report(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"benchmarks.json not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict) or not isinstance(data.get("benchmarks"), list):
        raise ValueError("input file is not a GuideLLM benchmarks.json report")
    return data


def finite_number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    value = float(value)
    if not math.isfinite(value):
        return None
    return value


def nearest_rank_percentile(values: list[float], p: int) -> float | None:
    if not values:
        return None
    sorted_values = sorted(values)
    index = math.ceil(p / 100 * len(sorted_values)) - 1
    index = max(0, min(index, len(sorted_values) - 1))
    return sorted_values[index]


def average(values: list[float]) -> float | None:
    if not values:
        return None
    return sum(values) / len(values)


def count_requests(benchmark: dict[str, Any], key: str) -> int:
    requests = benchmark.get("requests", {}).get(key, [])
    return len(requests) if isinstance(requests, list) else 0


def successful_requests(benchmark: dict[str, Any]) -> list[dict[str, Any]]:
    requests = benchmark.get("requests", {}).get("successful", [])
    return [req for req in requests if isinstance(req, dict)]


def extract_streams(benchmark: dict[str, Any]) -> int | str | None:
    strategy = benchmark.get("config", {}).get("strategy", {})
    if not isinstance(strategy, dict):
        return None
    for key in ("streams", "max_concurrency", "worker_count"):
        value = strategy.get(key)
        if value is not None:
            return value
    return None


def sum_request_field(requests: list[dict[str, Any]], key: str) -> int:
    total = 0
    for request in requests:
        value = request.get(key)
        if isinstance(value, bool):
            continue
        if isinstance(value, int):
            total += value
    return total


def benchmark_summary_rows(report: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for benchmark in report.get("benchmarks", []):
        if not isinstance(benchmark, dict):
            continue

        requests = successful_requests(benchmark)
        duration_s = finite_number(benchmark.get("duration"))
        prompt_tokens_total = sum_request_field(requests, "prompt_tokens")
        output_tokens_total = sum_request_field(requests, "output_tokens")
        total_tokens_total = sum_request_field(requests, "total_tokens")
        successful = len(requests)

        rows.append(
            {
                "streams": extract_streams(benchmark),
                "successful_requests": successful,
                "errored_requests": count_requests(benchmark, "errored"),
                "incomplete_requests": count_requests(benchmark, "incomplete"),
                "duration_s": duration_s,
                "prompt_tokens_total": prompt_tokens_total,
                "output_tokens_total": output_tokens_total,
                "total_tokens_total": total_tokens_total,
                "requests_per_s": successful / duration_s
                if duration_s and duration_s > 0
                else None,
                "output_tokens_per_s": output_tokens_total / duration_s
                if duration_s and duration_s > 0
                else None,
                "total_tokens_per_s": total_tokens_total / duration_s
                if duration_s and duration_s > 0
                else None,
            }
        )
    return rows


def metric_rows(report: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for benchmark in report.get("benchmarks", []):
        if not isinstance(benchmark, dict):
            continue

        streams = extract_streams(benchmark)
        requests = successful_requests(benchmark)
        successful = len(requests)
        errored = count_requests(benchmark, "errored")
        incomplete = count_requests(benchmark, "incomplete")
        duration_s = finite_number(benchmark.get("duration"))

        for metric, unit, request_key in REQUEST_METRICS:
            values = [
                value
                for request in requests
                if (value := finite_number(request.get(request_key))) is not None
            ]
            row: dict[str, Any] = {
                "streams": streams,
                "metric": metric,
                "unit": unit,
                "count": len(values),
                "mean": average(values),
                "successful_requests": successful,
                "errored_requests": errored,
                "incomplete_requests": incomplete,
                "duration_s": duration_s,
            }
            for p in PERCENTILES:
                row[f"p{p}"] = nearest_rank_percentile(values, p)
            rows.append(row)
    return rows


def format_cell(value: Any) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        if abs(value) >= 100:
            return f"{value:.2f}"
        return f"{value:.4f}".rstrip("0").rstrip(".")
    return str(value)


def markdown_table(headers: list[str], rows: list[dict[str, Any]]) -> str:
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(format_cell(row.get(h)) for h in headers) + " |")
    return "\n".join(lines)


def render_markdown(
    source_path: Path,
    report: dict[str, Any],
    summary_rows: list[dict[str, Any]],
    rows: list[dict[str, Any]],
) -> str:
    metadata = report.get("metadata", {})
    config = report.get("config", {})
    spec = config.get("spec", {}) if isinstance(config, dict) else {}
    backend = spec.get("backend", {}) if isinstance(spec, dict) else {}
    model = backend.get("model") if isinstance(backend, dict) else None
    backend_type = backend.get("kind") if isinstance(backend, dict) else None
    target = backend.get("target") if isinstance(backend, dict) else None
    request_format = backend.get("request_format") if isinstance(backend, dict) else None
    stream = backend.get("stream") if isinstance(backend, dict) else None

    summary_headers = [
        "streams",
        "successful_requests",
        "errored_requests",
        "incomplete_requests",
        "duration_s",
        "requests_per_s",
        "output_tokens_per_s",
        "total_tokens_per_s",
        "prompt_tokens_total",
        "output_tokens_total",
    ]
    metric_headers = [
        "streams",
        "metric",
        "unit",
        "count",
        "mean",
        "p50",
        "p90",
        "p95",
        "p99",
    ]

    lines = [
        "# GuideLLM Benchmark Summary",
        "",
        f"- Source: `{source_path}`",
        f"- Model: `{model or 'unknown'}`",
        f"- Backend: `{backend_type or 'unknown'}`",
        f"- Target: `{target or 'unknown'}`",
        f"- Request format: `{request_format or 'unknown'}`",
        f"- Stream: `{stream if stream is not None else 'unknown'}`",
        f"- GuideLLM version: `{metadata.get('guidellm_version') or 'unknown'}`",
        "",
        (
            "Percentiles are computed from `requests.successful` using "
            "nearest-rank semantics. The HTML report is not used."
        ),
        "",
        "## Benchmark Summary",
        "",
        markdown_table(summary_headers, summary_rows),
        "",
        "## Request Metric Percentiles",
        "",
        markdown_table(metric_headers, rows),
        "",
    ]
    return "\n".join(lines)


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    headers = [
        "streams",
        "metric",
        "unit",
        "count",
        "mean",
        "p50",
        "p90",
        "p95",
        "p99",
        "successful_requests",
        "errored_requests",
        "incomplete_requests",
        "duration_s",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=headers)
        writer.writeheader()
        for row in rows:
            writer.writerow({header: row.get(header) for header in headers})


def main() -> None:
    args = parse_args()
    report = load_report(args.json)
    summaries = benchmark_summary_rows(report)
    rows = metric_rows(report)
    markdown = render_markdown(args.json, report, summaries, rows)

    if args.markdown_out:
        write_text(args.markdown_out, markdown)
        print(args.markdown_out)
    if args.csv_out:
        write_csv(args.csv_out, rows)
        print(args.csv_out)
    if not args.markdown_out and not args.csv_out:
        print(markdown)


if __name__ == "__main__":
    main()
