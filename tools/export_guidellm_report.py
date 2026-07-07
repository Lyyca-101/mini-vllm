#!/usr/bin/env python3
"""Re-export a GuideLLM JSON report with the local fixed HTML template.

benchmarks.json is the only authoritative benchmark artifact. This tool only
changes the presentation template used by GuideLLM's own HTML formatter; it does
not parse, alter, recompute, or reinterpret benchmark metrics.
"""

from __future__ import annotations

import argparse
import asyncio
from importlib.metadata import version
from pathlib import Path

from guidellm.benchmark.outputs.html import GenerativeBenchmarkerHTML
from guidellm.benchmark.schemas.report import GenerativeBenchmarksReport
from guidellm.settings import settings


DEFAULT_TEMPLATE = (
    Path(__file__).resolve().parent / "guidellm_templates" / "v0.5.4-fixed.html"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Re-export GuideLLM benchmarks.json to HTML using a fixed template."
    )
    parser.add_argument(
        "--json",
        required=True,
        type=Path,
        help="Path to the authoritative GuideLLM benchmarks.json file.",
    )
    parser.add_argument(
        "--out",
        required=True,
        type=Path,
        help="Path to write the re-exported benchmarks.html file.",
    )
    parser.add_argument(
        "--template",
        default=DEFAULT_TEMPLATE,
        type=Path,
        help="Path to the fixed GuideLLM HTML template.",
    )
    return parser.parse_args()


async def export_html(json_path: Path, out_path: Path, template_path: Path) -> Path:
    json_path = json_path.resolve()
    out_path = out_path.resolve()
    template_path = template_path.resolve()

    if not json_path.is_file():
        raise FileNotFoundError(f"benchmarks.json not found: {json_path}")
    if not template_path.is_file():
        raise FileNotFoundError(f"fixed template not found: {template_path}")

    guidellm_version = version("guidellm")
    if guidellm_version != "0.7.1":
        print(
            "warning: fixed template was prepared for GuideLLM 0.7.1; "
            f"current version is {guidellm_version}"
        )

    report = GenerativeBenchmarksReport.load_file(json_path)

    original_source = settings.report_generation.source
    settings.report_generation.source = str(template_path)
    try:
        formatter = GenerativeBenchmarkerHTML(output_path=out_path)
        return await formatter.finalize(report)
    finally:
        settings.report_generation.source = original_source


def main() -> None:
    args = parse_args()
    result = asyncio.run(export_html(args.json, args.out, args.template))
    print(result)


if __name__ == "__main__":
    main()
