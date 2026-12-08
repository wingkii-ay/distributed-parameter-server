#!/usr/bin/env python
"""Render benchmark figures from a benchmark summary JSON file."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.experiments.plotting import create_figures, load_summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot benchmark results.")
    parser.add_argument(
        "--summary",
        default=str(PROJECT_ROOT / "results" / "benchmark_summary.json"),
        help="benchmark summary.json",
    )
    parser.add_argument(
        "--output-dir",
        action="append",
        dest="output_dirs",
        help="figure directory (repeatable)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    summary_path = Path(args.summary)
    if not summary_path.is_file():
        print(f"summary file not found: {summary_path}", file=sys.stderr)
        return 2

    output_dirs = args.output_dirs or [str(PROJECT_ROOT / "results" / "figures")]
    created = create_figures(load_summary(summary_path), [Path(p) for p in output_dirs])
    for path in created:
        print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
