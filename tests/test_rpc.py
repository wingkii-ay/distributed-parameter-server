"""RPC interface tests against a real gRPC server on an ephemeral port."""

from __future__ import annotations

import threading
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import grpc
import pytest

from src.common.config import AppConfig
from src.generated import parameter_server_pb2, parameter_server_pb2_grpc
from src.server.parameter_server import RunningServer, create_server
from src.worker.worker import WorkerClient


def _stub(server: RunningServer) -> tuple[grpc.Channel, parameter_server_pb2_grpc.ParameterServerStub]:
    channel = grpc.insecure_channel(server.address)
    return channel, parameter_server_pb2_grpc.ParameterServerStub(channel)


@pytest.fixture(scope="module")
def short_barrier_server(config: AppConfig) -> Iterator[RunningServer]:
    """A dedicated server whose barrier expires after 0.2 seconds."""
    server_config = replace(
        config, barrier=replace(config.barrier, timeout_seconds=0.2)
    )
    server = create_server(server_config)
    yield server
    server.stop(grace=0.0)


@pytest.fixture
def fresh_training_server(config: AppConfig) -> Iterator[RunningServer]:
    """A per-test server so a completed round cannot leak into other tests."""
    server_config = replace(
        config, barrier=replace(config.barrier, timeout_seconds=5.0)
    )
    server = create_server(server_config)
    yield server
    server.stop(grace=0.0)


def test_get_parameters_returns_configured_initial_state(
    running_server: RunningServer, config: AppConfig
) -> None:
    with WorkerClient(
        "worker_1", running_server.address, config.rpc.timeout_seconds
    ) as client:
        response = client.get_parameters()

    assert response.weights == pytest.approx(config.model.initial_weight)
    assert response.bias == pytest.approx(config.model.initial_bias)
    assert response.learning_rate == pytest.approx(config.model.learning_rate)
    assert response.round_id == 0


def test_both_workers_receive_identical_parameters(
    running_server: RunningServer, config: AppConfig
) -> None:
    with WorkerClient(
        "worker_1", running_server.address, config.rpc.timeout_seconds
    ) as first, WorkerClient(
        "worker_2", running_server.address, config.rpc.timeout_seconds
    ) as second:
        response_a = first.get_parameters()
        response_b = second.get_parameters()

    assert response_a.round_id == response_b.round_id
    assert response_a.weights == response_b.weights
    assert response_a.bias == response_b.bias


def test_workers_can_call_concurrently(
    running_server: RunningServer, config: AppConfig
) -> None:
    def fetch(worker_id: str):
        with WorkerClient(
            worker_id, running_server.address, config.rpc.timeout_seconds
        ) as client:
            return client.get_parameters()

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(fetch, config.workers.ids))

    assert len(results) == len(config.workers.ids) == 2
    assert {result.round_id for result in results} == {0}
    assert len({result.weights for result in results}) == 1


def test_get_parameters_rejects_unknown_worker(
    running_server: RunningServer,
) -> None:
    channel, stub = _stub(running_server)
    try:
        with pytest.raises(grpc.RpcError) as excinfo:
            stub.GetParameters(
                parameter_server_pb2.GetParametersRequest(worker_id="ghost"),
                timeout=5.0,
            )
    finally:
        channel.close()

    assert excinfo.value.code() == grpc.StatusCode.INVALID_ARGUMENT
    assert "ghost" in excinfo.value.details()


def test_get_parameters_rejects_empty_worker(running_server: RunningServer) -> None:
    channel, stub = _stub(running_server)
    try:
        with pytest.raises(grpc.RpcError) as excinfo:
            stub.GetParameters(
                parameter_server_pb2.GetParametersRequest(worker_id=""),
                timeout=5.0,
            )
    finally:
        channel.close()

    assert excinfo.value.code() == grpc.StatusCode.INVALID_ARGUMENT


def test_training_status_reports_expected_workers(
    running_server: RunningServer, config: AppConfig
) -> None:
    with WorkerClient(
        "worker_1", running_server.address, config.rpc.timeout_seconds
    ) as client:
        status = client.get_training_status()

    assert status.round_id == 0
    assert status.submitted_worker_count == 0
    assert status.expected_worker_count == len(config.workers.ids)
    assert status.training_complete is False
    assert status.training_failed is False
    assert status.error == ""
    assert status.weights == pytest.approx(config.model.initial_weight)
    assert status.bias == pytest.approx(config.model.initial_bias)


def test_submit_gradient_rejects_unknown_worker(
    running_server: RunningServer,
) -> None:
    channel, stub = _stub(running_server)
    request = parameter_server_pb2.SubmitGradientRequest(
        worker_id="ghost",
        round_id=0,
        grad_w=0.1,
        grad_b=0.2,
        sample_count=10,
        local_loss=1.0,
    )
    try:
        with pytest.raises(grpc.RpcError) as excinfo:
            stub.SubmitGradient(request, timeout=5.0)
    finally:
        channel.close()

    assert excinfo.value.code() == grpc.StatusCode.INVALID_ARGUMENT
    assert "ghost" in excinfo.value.details()


def test_submit_gradient_rejects_invalid_sample_count(
    running_server: RunningServer,
) -> None:
    channel, stub = _stub(running_server)
    try:
        with pytest.raises(grpc.RpcError) as excinfo:
            stub.SubmitGradient(
                parameter_server_pb2.SubmitGradientRequest(
                    worker_id="worker_1",
                    round_id=0,
                    grad_w=0.1,
                    grad_b=0.2,
                    sample_count=0,
                    local_loss=1.0,
                ),
                timeout=5.0,
            )
    finally:
        channel.close()

    assert excinfo.value.code() == grpc.StatusCode.INVALID_ARGUMENT
    assert "sample_count" in excinfo.value.details()


def test_barrier_timeout_is_reported_before_rpc_deadline(
    short_barrier_server: RunningServer, config: AppConfig
) -> None:
    channel, stub = _stub(short_barrier_server)
    started = time.monotonic()
    try:
        response = stub.SubmitGradient(
            parameter_server_pb2.SubmitGradientRequest(
                worker_id="worker_1",
                round_id=0,
                grad_w=0.1,
                grad_b=0.2,
                sample_count=10,
                local_loss=1.0,
            ),
            timeout=10.0,
        )
        status = stub.GetTrainingStatus(
            parameter_server_pb2.GetTrainingStatusRequest(), timeout=5.0
        )
    finally:
        channel.close()
    elapsed = time.monotonic() - started

    assert response.success is False
    assert "barrier timeout" in response.error.lower()
    # The server returned its explicit failure long before the 10s RPC
    # deadline, and the parameters were not updated.
    assert elapsed < 5.0
    assert status.round_id == 0
    assert status.weights == pytest.approx(config.model.initial_weight)
    assert status.bias == pytest.approx(config.model.initial_bias)
    assert status.training_failed is True
    assert "barrier timeout" in status.error.lower()


def test_one_round_through_rpc_updates_exactly_once(
    fresh_training_server: RunningServer, config: AppConfig
) -> None:
    """T04/T05/T06/T07 through the real RPC boundary."""
    channel, stub = _stub(fresh_training_server)
    first_response: dict[str, parameter_server_pb2.SubmitGradientResponse] = {}

    def submit_worker_1() -> None:
        first_response["value"] = stub.SubmitGradient(
            parameter_server_pb2.SubmitGradientRequest(
                worker_id="worker_1",
                round_id=0,
                grad_w=1.0,
                grad_b=2.0,
                sample_count=10,
                local_loss=0.5,
            ),
            timeout=10.0,
        )

    try:
        thread = threading.Thread(target=submit_worker_1, daemon=True)
        thread.start()

        deadline = time.monotonic() + 2.0
        status = None
        while time.monotonic() < deadline:
            status = stub.GetTrainingStatus(
                parameter_server_pb2.GetTrainingStatusRequest(), timeout=2.0
            )
            if status.submitted_worker_count == 1:
                break
            time.sleep(0.01)
        else:
            pytest.fail("worker_1 submission was not registered within 2s")

        # T06: one worker submitted, but the round is not applied yet.
        assert status.round_id == 0
        assert status.weights == pytest.approx(config.model.initial_weight)
        assert status.bias == pytest.approx(config.model.initial_bias)

        # T07: the second submission completes the round exactly once.
        second = stub.SubmitGradient(
            parameter_server_pb2.SubmitGradientRequest(
                worker_id="worker_2",
                round_id=0,
                grad_w=3.0,
                grad_b=4.0,
                sample_count=10,
                local_loss=1.5,
            ),
            timeout=10.0,
        )
        thread.join(5.0)
        assert not thread.is_alive(), "worker_1 RPC was not released by the barrier"

        first = first_response["value"]
        assert first.success and second.success
        assert first.completed_round == second.completed_round == 1
        assert first.updated_weights == pytest.approx(second.updated_weights)
        assert first.updated_bias == pytest.approx(second.updated_bias)

        expected_weights = (
            config.model.initial_weight - config.model.learning_rate * 2.0
        )
        expected_bias = config.model.initial_bias - config.model.learning_rate * 3.0
        assert second.updated_weights == pytest.approx(expected_weights)
        assert second.updated_bias == pytest.approx(expected_bias)

        final_status = stub.GetTrainingStatus(
            parameter_server_pb2.GetTrainingStatusRequest(), timeout=2.0
        )
        assert final_status.round_id == 1
        assert final_status.submitted_worker_count == 0
        assert final_status.weights == pytest.approx(expected_weights)
        assert final_status.bias == pytest.approx(expected_bias)
    finally:
        channel.close()
