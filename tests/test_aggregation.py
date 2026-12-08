"""Independent tests for sample-weighted aggregation (PROJECT_SPEC.md 4.3/16.1).

No gRPC and no barrier machinery is involved here; these tests pin down the
mathematical rules on their own.
"""

from __future__ import annotations

import pytest

from src.common.config import AppConfig
from src.server.aggregator import (
    AggregatedUpdate,
    WorkerGradient,
    aggregate,
    apply_update,
)
from src.worker.local_dataset import generate_dataset, split_dataset
from src.worker.model import LinearModel


def test_equal_sample_counts_average_gradients_and_losses() -> None:
    update = aggregate(
        [
            WorkerGradient("worker_1", 1.0, 2.0, 10, 0.5),
            WorkerGradient("worker_2", 3.0, 4.0, 10, 1.5),
        ]
    )

    assert update.grad_weights == pytest.approx(2.0)
    assert update.grad_bias == pytest.approx(3.0)
    assert update.global_loss == pytest.approx(1.0)
    assert update.total_samples == 20


def test_uneven_sample_counts_are_weighted_by_sample_count() -> None:
    update = aggregate(
        [
            WorkerGradient("worker_1", 1.0, 2.0, 10, 0.5),
            WorkerGradient("worker_2", 3.0, 4.0, 30, 1.5),
        ]
    )

    assert update.grad_weights == pytest.approx(2.5)
    assert update.grad_bias == pytest.approx(3.5)
    assert update.global_loss == pytest.approx(1.25)
    assert update.total_samples == 40


def test_single_worker_aggregation_is_identity() -> None:
    update = aggregate([WorkerGradient("worker_1", -1.5, 2.25, 7, 0.75)])

    assert update.grad_weights == pytest.approx(-1.5)
    assert update.grad_bias == pytest.approx(2.25)
    assert update.global_loss == pytest.approx(0.75)
    assert update.total_samples == 7


def test_apply_update_uses_gradient_descent_rule() -> None:
    update = AggregatedUpdate(
        grad_weights=2.0, grad_bias=-4.0, global_loss=0.5, total_samples=10
    )

    weights, bias = apply_update(1.0, 3.0, update, learning_rate=0.1)

    assert weights == pytest.approx(0.8)
    assert bias == pytest.approx(3.4)


def test_aggregation_matches_full_dataset_gradient(config: AppConfig) -> None:
    dataset = generate_dataset(config.dataset)
    parts = split_dataset(dataset, 2, config.dataset.seed)
    model = LinearModel(0.4, -0.7)

    full_grad_weights, full_grad_bias = model.gradients(dataset.x, dataset.y)
    full_loss = model.loss(dataset.x, dataset.y)

    submissions = []
    for index, part in enumerate(parts):
        grad_weights, grad_bias = model.gradients(part.x, part.y)
        submissions.append(
            WorkerGradient(
                worker_id=f"worker_{index + 1}",
                grad_weights=grad_weights,
                grad_bias=grad_bias,
                sample_count=len(part),
                local_loss=model.loss(part.x, part.y),
            )
        )
    update = aggregate(submissions)

    assert update.grad_weights == pytest.approx(full_grad_weights, abs=1e-12)
    assert update.grad_bias == pytest.approx(full_grad_bias, abs=1e-12)
    assert update.global_loss == pytest.approx(full_loss, abs=1e-12)
    assert update.total_samples == len(dataset)


@pytest.mark.parametrize(
    "submissions",
    [
        [],
        [WorkerGradient("worker_1", 1.0, 2.0, 0, 0.5)],
        [WorkerGradient("worker_1", 1.0, 2.0, -3, 0.5)],
        [WorkerGradient("worker_1", float("nan"), 2.0, 10, 0.5)],
        [WorkerGradient("worker_1", 1.0, float("inf"), 10, 0.5)],
        [WorkerGradient("worker_1", 1.0, 2.0, 10, float("nan"))],
        [
            WorkerGradient("worker_1", 1.0, 2.0, 10, 0.5),
            WorkerGradient("worker_1", 3.0, 4.0, 10, 0.5),
        ],
    ],
)
def test_aggregate_rejects_invalid_submissions(
    submissions: list[WorkerGradient],
) -> None:
    with pytest.raises(ValueError):
        aggregate(submissions)
