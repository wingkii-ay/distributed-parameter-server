"""Worker process and gRPC client.

The worker runs the synchronous training loop: the first round fetches the
global parameters with ``GetParameters``; every later round uses the updated
parameters returned by ``SubmitGradient`` (PROJECT_SPEC.md 16.2).
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time

import grpc

from src.common.config import DEFAULT_CONFIG_PATH, AppConfig, ConfigError, load_config
from src.common.logger import setup_logging
from src.generated import parameter_server_pb2, parameter_server_pb2_grpc
from src.worker.local_dataset import build_worker_datasets
from src.worker.model import LinearModel

LOGGER = logging.getLogger(__name__)

_RETRYABLE_CODES = frozenset(
    {grpc.StatusCode.UNAVAILABLE, grpc.StatusCode.DEADLINE_EXCEEDED}
)


class WorkerClient:
    """Thin gRPC client used by the worker process and by the tests."""

    def __init__(
        self,
        worker_id: str,
        address: str,
        timeout_seconds: float = 10.0,
        submit_timeout_seconds: float | None = None,
    ) -> None:
        self.worker_id = worker_id
        self.address = address
        self._timeout = timeout_seconds
        self._submit_timeout = (
            timeout_seconds if submit_timeout_seconds is None else submit_timeout_seconds
        )
        self._channel = grpc.insecure_channel(address)
        self._stub = parameter_server_pb2_grpc.ParameterServerStub(self._channel)

    def get_parameters(self) -> parameter_server_pb2.GetParametersResponse:
        request = parameter_server_pb2.GetParametersRequest(worker_id=self.worker_id)
        return self._stub.GetParameters(request, timeout=self._timeout)

    def get_training_status(
        self,
    ) -> parameter_server_pb2.GetTrainingStatusResponse:
        request = parameter_server_pb2.GetTrainingStatusRequest()
        return self._stub.GetTrainingStatus(request, timeout=self._timeout)

    def submit_gradient(
        self,
        *,
        round_id: int,
        grad_weights: float,
        grad_bias: float,
        sample_count: int,
        local_loss: float,
    ) -> parameter_server_pb2.SubmitGradientResponse:
        request = parameter_server_pb2.SubmitGradientRequest(
            worker_id=self.worker_id,
            round_id=round_id,
            grad_w=grad_weights,
            grad_b=grad_bias,
            sample_count=sample_count,
            local_loss=local_loss,
        )
        return self._stub.SubmitGradient(request, timeout=self._submit_timeout)

    def close(self) -> None:
        self._channel.close()

    def __enter__(self) -> "WorkerClient":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()


def wait_for_server(
    client: WorkerClient, timeout_seconds: float, retry_interval_seconds: float
) -> parameter_server_pb2.GetParametersResponse:
    """Retry GetParameters until the server is reachable or the timeout expires."""
    deadline = time.monotonic() + timeout_seconds
    while True:
        try:
            return client.get_parameters()
        except grpc.RpcError as exc:
            if exc.code() not in _RETRYABLE_CODES:
                raise
            if time.monotonic() >= deadline:
                raise TimeoutError(
                    f"Parameter Server at {client.address} was not ready within "
                    f"{timeout_seconds:.1f}s (last error: {exc.code().name})"
                ) from exc
            time.sleep(retry_interval_seconds)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run a worker in the synchronous distributed training."
    )
    parser.add_argument(
        "--worker-id", required=True, help="worker id, e.g. worker_1"
    )
    parser.add_argument(
        "--config", default=str(DEFAULT_CONFIG_PATH), help="path to config.json"
    )
    return parser.parse_args(argv)


def _parameters_payload(
    response: parameter_server_pb2.GetParametersResponse,
) -> dict[str, float | int]:
    return {
        "weights": response.weights,
        "bias": response.bias,
        "round_id": response.round_id,
        "learning_rate": response.learning_rate,
    }


def _status_payload(
    response: parameter_server_pb2.GetTrainingStatusResponse,
) -> dict[str, float | int | bool | str]:
    return {
        "round_id": response.round_id,
        "submitted_worker_count": response.submitted_worker_count,
        "expected_worker_count": response.expected_worker_count,
        "weights": response.weights,
        "bias": response.bias,
        "training_complete": response.training_complete,
        "training_failed": response.training_failed,
        "error": response.error,
    }


def _train(
    config: AppConfig,
    worker_id: str,
    client: WorkerClient,
    initial: parameter_server_pb2.GetParametersResponse,
) -> int:
    dataset = build_worker_datasets(config.dataset, config.workers.ids)[worker_id]
    model = LinearModel(initial.weights, initial.bias)
    round_id = int(initial.round_id)
    start_round = round_id
    started_at = time.monotonic()

    LOGGER.info(
        "local dataset: %d samples; starting at round %d with weights=%.6f bias=%.6f",
        len(dataset),
        round_id,
        model.weights,
        model.bias,
    )

    if round_id >= config.training.num_rounds:
        LOGGER.info(
            "training already complete: current round_id=%d >= configured "
            "rounds=%d",
            round_id,
            config.training.num_rounds,
        )
        return 0

    while round_id < config.training.num_rounds:
        # Loss and gradient are computed with the same (pre-update) parameters
        # for this round (PROJECT_SPEC.md 16.1).
        local_loss = model.loss(dataset.x, dataset.y)
        grad_weights, grad_bias = model.gradients(dataset.x, dataset.y)

        try:
            response = client.submit_gradient(
                round_id=round_id,
                grad_weights=grad_weights,
                grad_bias=grad_bias,
                sample_count=len(dataset),
                local_loss=local_loss,
            )
        except grpc.RpcError as exc:
            LOGGER.error(
                "SubmitGradient failed in round %d: %s (%s); check the "
                "barrier timeout (%.1fs) and client deadline",
                round_id,
                exc.code(),
                exc.details(),
                config.barrier.timeout_seconds,
            )
            return 1

        if not response.success:
            LOGGER.error(
                "round %d rejected by Parameter Server: %s",
                round_id,
                response.error,
            )
            return 1

        if response.completed_round != round_id + 1:
            LOGGER.error(
                "unexpected completed_round %d for round %d; aborting to avoid "
                "using inconsistent parameters",
                response.completed_round,
                round_id,
            )
            return 1

        model = LinearModel(response.updated_weights, response.updated_bias)
        round_id = int(response.completed_round)
        LOGGER.info(
            "round %d done: samples=%d local_loss=%.6f grad=(%.6f, %.6f) "
            "-> weights=%.6f bias=%.6f",
            round_id - 1,
            len(dataset),
            local_loss,
            grad_weights,
            grad_bias,
            model.weights,
            model.bias,
        )

    elapsed = time.monotonic() - started_at
    final_loss = model.loss(dataset.x, dataset.y)
    LOGGER.info(
        "training complete: rounds %d..%d, final local_loss=%.6f, "
        "weights=%.6f bias=%.6f, elapsed=%.3fs",
        start_round,
        round_id - 1,
        final_loss,
        model.weights,
        model.bias,
        elapsed,
    )
    return 0


def _run(config: AppConfig, worker_id: str) -> int:
    submit_timeout = (
        config.barrier.timeout_seconds + config.rpc.submit_timeout_grace_seconds
    )
    LOGGER.info(
        "worker %s connecting to %s (rpc timeout %.1fs, submit deadline %.1fs)",
        worker_id,
        config.server.address,
        config.rpc.timeout_seconds,
        submit_timeout,
    )
    with WorkerClient(
        worker_id,
        config.server.address,
        config.rpc.timeout_seconds,
        submit_timeout,
    ) as client:
        try:
            parameters = wait_for_server(
                client,
                config.workers.startup_timeout_seconds,
                config.workers.connect_retry_interval_seconds,
            )
        except TimeoutError as exc:
            LOGGER.error("%s", exc)
            return 1
        except grpc.RpcError as exc:
            LOGGER.error("GetParameters failed: %s (%s)", exc.code(), exc.details())
            return 1

        LOGGER.info(
            "connected; GetParameters -> %s",
            json.dumps(_parameters_payload(parameters), ensure_ascii=False),
        )

        try:
            status = client.get_training_status()
        except grpc.RpcError as exc:
            LOGGER.error(
                "GetTrainingStatus failed: %s (%s)", exc.code(), exc.details()
            )
            return 1
        LOGGER.info(
            "initial GetTrainingStatus -> %s",
            json.dumps(_status_payload(status), ensure_ascii=False),
        )

        return _train(config, worker_id, client, parameters)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        config = load_config(args.config)
    except ConfigError as exc:
        print(f"configuration error: {exc}", file=sys.stderr)
        return 2

    if args.worker_id not in config.workers.ids:
        print(
            f"worker_id {args.worker_id!r} is not listed in workers.ids "
            f"({list(config.workers.ids)})",
            file=sys.stderr,
        )
        return 2

    setup_logging(
        config.logging.level, config.logging.directory, f"{args.worker_id}.log"
    )
    return _run(config, args.worker_id)


if __name__ == "__main__":
    raise SystemExit(main())
