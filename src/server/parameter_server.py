"""Parameter Server gRPC service.

RPC handlers delegate to :class:`SynchronousTrainer`, which owns the global
parameters and the synchronous gradient barrier (PROJECT_SPEC.md 4.5/16.3).
"""

from __future__ import annotations

import logging
from concurrent import futures
from dataclasses import dataclass

import grpc

from src.common.config import AppConfig
from src.generated import parameter_server_pb2, parameter_server_pb2_grpc
from src.server.checkpoint import CheckpointManager
from src.server.metrics import MetricsWriter
from src.server.trainer import InvalidSubmissionError, SynchronousTrainer

LOGGER = logging.getLogger(__name__)


class ParameterServerServicer(parameter_server_pb2_grpc.ParameterServerServicer):
    """Implements the ParameterServer service defined in the proto file."""

    def __init__(self, config: AppConfig) -> None:
        self._config = config
        self._worker_ids = frozenset(config.workers.ids)
        checkpoint = (
            CheckpointManager(config.checkpoint)
            if config.checkpoint.enabled
            else None
        )
        if checkpoint is None:
            LOGGER.info("checkpointing is disabled")
        metrics = MetricsWriter(config.metrics) if config.metrics.enabled else None
        if metrics is None:
            LOGGER.info("metrics collection is disabled")
        self._trainer = SynchronousTrainer(
            config, checkpoint=checkpoint, metrics=metrics
        )

    def _require_known_worker(
        self, worker_id: str, context: grpc.ServicerContext
    ) -> None:
        """Reject empty or unregistered worker ids.

        Dynamic worker join/leave is out of scope (PROJECT_SPEC.md section 12),
        so the set of workers is fixed by the configuration.
        """
        if not worker_id:
            context.abort(
                grpc.StatusCode.INVALID_ARGUMENT, "worker_id must not be empty"
            )
        if worker_id not in self._worker_ids:
            context.abort(
                grpc.StatusCode.INVALID_ARGUMENT,
                f"unknown worker_id: {worker_id!r}",
            )

    def GetParameters(
        self,
        request: parameter_server_pb2.GetParametersRequest,
        context: grpc.ServicerContext,
    ) -> parameter_server_pb2.GetParametersResponse:
        self._require_known_worker(request.worker_id, context)
        snapshot = self._trainer.snapshot()
        LOGGER.info(
            "GetParameters worker_id=%s round_id=%d",
            request.worker_id,
            snapshot.round_id,
        )
        return parameter_server_pb2.GetParametersResponse(
            weights=snapshot.weights,
            bias=snapshot.bias,
            round_id=snapshot.round_id,
            learning_rate=snapshot.learning_rate,
        )

    def SubmitGradient(
        self,
        request: parameter_server_pb2.SubmitGradientRequest,
        context: grpc.ServicerContext,
    ) -> parameter_server_pb2.SubmitGradientResponse:
        try:
            result = self._trainer.submit(
                worker_id=request.worker_id,
                round_id=int(request.round_id),
                grad_weights=float(request.grad_w),
                grad_bias=float(request.grad_b),
                sample_count=int(request.sample_count),
                local_loss=float(request.local_loss),
            )
        except InvalidSubmissionError as exc:
            context.abort(grpc.StatusCode.INVALID_ARGUMENT, str(exc))
            raise  # pragma: no cover - context.abort always raises

        return parameter_server_pb2.SubmitGradientResponse(
            success=result.success,
            completed_round=result.completed_round,
            updated_weights=result.weights,
            updated_bias=result.bias,
            error=result.error,
        )

    def GetTrainingStatus(
        self,
        request: parameter_server_pb2.GetTrainingStatusRequest,
        _context: grpc.ServicerContext,
    ) -> parameter_server_pb2.GetTrainingStatusResponse:
        status = self._trainer.status()
        return parameter_server_pb2.GetTrainingStatusResponse(
            round_id=status.round_id,
            submitted_worker_count=status.submitted_worker_count,
            expected_worker_count=status.expected_worker_count,
            weights=status.weights,
            bias=status.bias,
            training_complete=status.training_complete,
            training_failed=status.training_failed,
            error=status.error,
        )


@dataclass(frozen=True)
class RunningServer:
    server: grpc.Server
    port: int
    address: str

    def stop(self, grace: float = 5.0) -> None:
        self.server.stop(grace).wait()


def create_server(config: AppConfig) -> RunningServer:
    """Create, bind and start the gRPC server.

    ``server.port == 0`` binds an ephemeral port, which is used by the tests to
    avoid clashes with a manually started server.
    """
    grpc_server = grpc.server(
        futures.ThreadPoolExecutor(max_workers=config.server.max_workers)
    )
    servicer = ParameterServerServicer(config)
    parameter_server_pb2_grpc.add_ParameterServerServicer_to_server(
        servicer, grpc_server
    )

    bind_address = f"{config.server.host}:{config.server.port}"
    port = grpc_server.add_insecure_port(bind_address)
    if port == 0:
        raise RuntimeError(f"failed to bind gRPC server to {bind_address}")

    grpc_server.start()
    LOGGER.info(
        "Parameter Server listening on %s:%d (expected workers: %d, "
        "barrier timeout: %.1fs, rounds: %d)",
        config.server.host,
        port,
        len(config.workers.ids),
        config.barrier.timeout_seconds,
        config.training.num_rounds,
    )
    return RunningServer(
        server=grpc_server,
        port=port,
        address=f"{config.server.host}:{port}",
    )


def serve(config: AppConfig) -> None:
    """Run the server until interrupted."""
    running = create_server(config)
    LOGGER.info(
        "Parameter Server ready (workers=%s); press Ctrl+C to stop",
        ", ".join(config.workers.ids),
    )
    try:
        running.server.wait_for_termination()
    except KeyboardInterrupt:
        LOGGER.info("Shutdown requested")
    finally:
        running.stop()
        LOGGER.info("Parameter Server stopped")
