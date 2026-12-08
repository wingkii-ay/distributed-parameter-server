#!/usr/bin/env python
"""Launch the configured worker processes and wait for training to finish."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.common.config import DEFAULT_CONFIG_PATH, ConfigError, load_config


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Start the configured worker processes."
    )
    parser.add_argument(
        "--config", default=str(DEFAULT_CONFIG_PATH), help="path to config.json"
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        config = load_config(args.config)
    except ConfigError as exc:
        print(f"configuration error: {exc}", file=sys.stderr)
        return 2

    # A worker retries the connection for startup_timeout_seconds and may then
    # wait up to one barrier timeout for its peer. The margin keeps this driver
    # from killing healthy workers that are training or waiting at the barrier.
    per_worker_timeout = (
        config.workers.startup_timeout_seconds
        + config.barrier.timeout_seconds
        + 4 * config.rpc.timeout_seconds
        + 60
    )

    processes: list[tuple[str, subprocess.Popen[bytes]]] = []
    for worker_id in config.workers.ids:
        command = [
            sys.executable,
            "-m",
            "src.worker.worker",
            "--worker-id",
            worker_id,
            "--config",
            str(config.source),
        ]
        print(f"[start_workers] launching {worker_id}")
        processes.append(
            (
                worker_id,
                subprocess.Popen(command, cwd=str(PROJECT_ROOT)),
            )
        )

    failures: list[tuple[str, int]] = []
    for worker_id, process in processes:
        try:
            exit_code = process.wait(timeout=per_worker_timeout)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
            print(
                f"[start_workers] {worker_id} did not exit within "
                f"{per_worker_timeout:.0f}s and was killed"
            )
            exit_code = -1
        if exit_code != 0:
            failures.append((worker_id, exit_code))

    if failures:
        for worker_id, exit_code in failures:
            print(f"[start_workers] {worker_id} failed with exit code {exit_code}")
        return 1

    print(
        f"[start_workers] all {len(processes)} workers finished training "
        "successfully"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
