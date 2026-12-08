#!/usr/bin/env python
"""Start a Parameter Server plus all workers and run a complete training session.

This launches real, independent OS processes:

    PS process ── gRPC ──> worker_1 process
                       └──> worker_2 process

After the workers exit, the final training status is queried and printed as a
single ``TRAINING_SUMMARY {json}`` line for scripts/tests to consume.
"""

from __future__ import annotations

import argparse
import json
import logging
import subprocess
import sys
import tempfile
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import grpc

from src.common.config import DEFAULT_CONFIG_PATH, AppConfig, ConfigError, load_config
from src.common.logger import setup_logging
from src.generated import parameter_server_pb2, parameter_server_pb2_grpc

LOGGER = logging.getLogger(__name__)

_RETRYABLE_CODES = frozenset(
    {grpc.StatusCode.UNAVAILABLE, grpc.StatusCode.DEADLINE_EXCEEDED}
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run a complete multi-process training session."
    )
    parser.add_argument(
        "--config", default=str(DEFAULT_CONFIG_PATH), help="path to config.json"
    )
    parser.add_argument(
        "--worker-count",
        type=int,
        choices=(1, 2),
        default=None,
        help="override the number of workers (first N worker ids from config)",
    )
    parser.add_argument(
        "--checkpoint-dir",
        default=None,
        help="override checkpoint.dir for this run (use a fresh directory)",
    )
    return parser.parse_args(argv)


def _derive_config(
    args: argparse.Namespace, config: AppConfig
) -> tuple[Path, Path | None]:
    """Write a temporary derived config when CLI overrides are present."""
    if args.worker_count is None and args.checkpoint_dir is None:
        return Path(config.source), None

    data = json.loads(Path(config.source).read_text(encoding="utf-8"))
    if args.worker_count is not None:
        ids = data["workers"]["ids"]
        if len(ids) < args.worker_count:
            raise ValueError(
                f"--worker-count {args.worker_count} exceeds configured "
                f"workers {ids}"
            )
        data["workers"]["ids"] = ids[: args.worker_count]
    if args.checkpoint_dir is not None:
        data["checkpoint"]["dir"] = str(
            Path(args.checkpoint_dir).expanduser().resolve()
        )

    handle = tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        suffix=".json",
        prefix="ps_run_config_",
        delete=False,
    )
    try:
        json.dump(data, handle, ensure_ascii=False, indent=2)
    finally:
        handle.close()
    return Path(handle.name), Path(handle.name)


def wait_until_ready(
    config: AppConfig, server_process: subprocess.Popen[bytes], timeout: float
) -> None:
    """Wait until GetTrainingStatus succeeds or fail fast if the PS exits."""
    channel = grpc.insecure_channel(config.server.address)
    stub = parameter_server_pb2_grpc.ParameterServerStub(channel)
    deadline = time.monotonic() + timeout
    try:
        while True:
            if server_process.poll() is not None:
                raise RuntimeError(
                    "Parameter Server exited before becoming ready "
                    f"(exit code {server_process.returncode})"
                )
            try:
                stub.GetTrainingStatus(
                    parameter_server_pb2.GetTrainingStatusRequest(), timeout=2.0
                )
                return
            except grpc.RpcError as exc:
                if exc.code() not in _RETRYABLE_CODES:
                    raise
                if time.monotonic() >= deadline:
                    raise TimeoutError(
                        f"Parameter Server at {config.server.address} was not "
                        f"ready within {timeout:.0f}s"
                    ) from exc
                time.sleep(0.2)
    finally:
        channel.close()


def read_status(config: AppConfig) -> parameter_server_pb2.GetTrainingStatusResponse:
    channel = grpc.insecure_channel(config.server.address)
    try:
        stub = parameter_server_pb2_grpc.ParameterServerStub(channel)
        return stub.GetTrainingStatus(
            parameter_server_pb2.GetTrainingStatusRequest(),
            timeout=config.rpc.timeout_seconds,
        )
    finally:
        channel.close()


def _terminate(process: subprocess.Popen[bytes] | None) -> None:
    if process is None or process.poll() is not None:
        return
    process.terminate()
    try:
        process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    temp_config_path: Path | None = None
    try:
        config = load_config(args.config)
        effective_path, temp_config_path = _derive_config(args, config)
        if temp_config_path is not None:
            config = load_config(effective_path)
    except (ConfigError, ValueError) as exc:
        if temp_config_path is not None:
            temp_config_path.unlink(missing_ok=True)
        print(f"configuration error: {exc}", file=sys.stderr)
        return 2

    setup_logging(config.logging.level, config.logging.directory, "run_training.log")
    LOGGER.info(
        "effective configuration: workers=%s checkpoint=%s",
        list(config.workers.ids),
        config.checkpoint.directory,
    )

    server_command = [
        sys.executable,
        str(PROJECT_ROOT / "scripts" / "start_server.py"),
        "--config",
        str(config.source),
    ]
    workers_command = [
        sys.executable,
        str(PROJECT_ROOT / "scripts" / "start_workers.py"),
        "--config",
        str(config.source),
    ]

    LOGGER.info("starting Parameter Server process")
    server_process = subprocess.Popen(server_command, cwd=str(PROJECT_ROOT))
    workers_process: subprocess.Popen[bytes] | None = None
    training_timeout = (
        config.workers.startup_timeout_seconds
        + config.barrier.timeout_seconds
        + 2.0 * config.training.num_rounds
        + 120.0
    )
    exit_code = 1
    status: parameter_server_pb2.GetTrainingStatusResponse | None = None

    try:
        wait_until_ready(
            config,
            server_process,
            config.workers.startup_timeout_seconds + 10.0,
        )
        LOGGER.info(
            "Parameter Server ready at %s; starting %d worker processes",
            config.server.address,
            len(config.workers.ids),
        )

        workers_started = time.perf_counter()
        workers_process = subprocess.Popen(workers_command, cwd=str(PROJECT_ROOT))
        exit_code = workers_process.wait(timeout=training_timeout)
        training_seconds = time.perf_counter() - workers_started
        if exit_code != 0:
            LOGGER.error("worker driver exited with code %d", exit_code)

        status = read_status(config)
        summary = {
            "round_id": status.round_id,
            "expected_rounds": config.training.num_rounds,
            "worker_count": len(config.workers.ids),
            "weights": status.weights,
            "bias": status.bias,
            "training_complete": status.training_complete,
            "training_failed": status.training_failed,
            "training_seconds": training_seconds,
            "error": status.error,
        }
        print("TRAINING_SUMMARY " + json.dumps(summary, ensure_ascii=False))
        if status.training_failed or not status.training_complete:
            exit_code = 1
    except subprocess.TimeoutExpired:
        LOGGER.error("workers did not finish within %.0fs", training_timeout)
        exit_code = 1
    except Exception as exc:  # noqa: BLE001 - report orchestration errors clearly
        LOGGER.error("training orchestration failed: %s", exc)
        exit_code = 1
    finally:
        _terminate(workers_process)
        _terminate(server_process)
        if temp_config_path is not None:
            try:
                temp_config_path.unlink(missing_ok=True)
            except OSError:
                pass

    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
