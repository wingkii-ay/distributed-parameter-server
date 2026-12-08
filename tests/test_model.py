"""Stage 2 tests: dataset generation/splitting, loss, gradients, convergence.

The reference implementations below use plain Python loops so that they are
independent of the NumPy vectorized implementation under test.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from src.common.config import AppConfig
from src.worker.local_dataset import (
    Dataset,
    build_worker_datasets,
    generate_dataset,
    split_dataset,
)
from src.worker.model import LinearModel, fit_full_batch_local


def reference_loss(
    x: np.ndarray, y: np.ndarray, weights: float, bias: float
) -> float:
    total = 0.0
    for x_i, y_i in zip(x.tolist(), y.tolist()):
        residual = weights * x_i + bias - y_i
        total += residual * residual
    return total / (2.0 * len(x))


def reference_gradients(
    x: np.ndarray, y: np.ndarray, weights: float, bias: float
) -> tuple[float, float]:
    sum_weights = 0.0
    sum_bias = 0.0
    for x_i, y_i in zip(x.tolist(), y.tolist()):
        residual = weights * x_i + bias - y_i
        sum_weights += residual * x_i
        sum_bias += residual
    count = float(len(x))
    return sum_weights / count, sum_bias / count


@pytest.fixture
def tiny_xy() -> tuple[np.ndarray, np.ndarray]:
    return (
        np.array([0.0, 1.0, 2.0, -1.0, 3.5, -2.5]),
        np.array([1.0, 2.5, 3.0, -0.5, 9.0, -1.5]),
    )


def test_loss_matches_independent_reference(
    tiny_xy: tuple[np.ndarray, np.ndarray],
) -> None:
    x, y = tiny_xy
    model = LinearModel(weights=0.7, bias=-0.4)

    expected = reference_loss(x, y, 0.7, -0.4)

    assert model.loss(x, y) == pytest.approx(expected, rel=1e-12, abs=1e-12)


def test_gradients_match_independent_reference(
    tiny_xy: tuple[np.ndarray, np.ndarray],
) -> None:
    x, y = tiny_xy
    model = LinearModel(weights=0.7, bias=-0.4)

    expected = reference_gradients(x, y, 0.7, -0.4)
    actual = model.gradients(x, y)

    assert actual[0] == pytest.approx(expected[0], rel=1e-12, abs=1e-12)
    assert actual[1] == pytest.approx(expected[1], rel=1e-12, abs=1e-12)


def test_gradient_is_zero_at_true_parameters_without_noise(
    config: AppConfig,
) -> None:
    settings = replace(config.dataset, num_samples=500, noise_std=0.0, seed=7)
    dataset = generate_dataset(settings)
    model = LinearModel(settings.true_weight, settings.true_bias)

    grad_weights, grad_bias = model.gradients(dataset.x, dataset.y)

    assert grad_weights == pytest.approx(0.0, abs=1e-12)
    assert grad_bias == pytest.approx(0.0, abs=1e-12)


def test_dataset_generation_is_deterministic(config: AppConfig) -> None:
    first = generate_dataset(config.dataset)
    second = generate_dataset(config.dataset)
    different_seed = generate_dataset(replace(config.dataset, seed=43))

    np.testing.assert_array_equal(first.x, second.x)
    np.testing.assert_array_equal(first.y, second.y)
    assert not np.array_equal(first.x, different_seed.x)


def test_dataset_follows_linear_relation_with_noise(config: AppConfig) -> None:
    dataset = generate_dataset(config.dataset)
    residuals = dataset.y - (
        config.dataset.true_weight * dataset.x + config.dataset.true_bias
    )

    assert len(dataset) == config.dataset.num_samples
    assert float(residuals.mean()) == pytest.approx(0.0, abs=0.03)
    assert float(residuals.std()) == pytest.approx(
        config.dataset.noise_std, rel=0.03
    )


def test_split_is_disjoint_and_complete(config: AppConfig) -> None:
    # An odd sample count exercises the remainder distribution.
    settings = replace(config.dataset, num_samples=10001)
    dataset = generate_dataset(settings)
    parts = split_dataset(dataset, 2, settings.seed)

    combined_x = np.concatenate([part.x for part in parts])
    combined_y = np.concatenate([part.y for part in parts])

    assert combined_x.size == len(dataset)

    # Sorting both the concatenated shards and the original dataset by (x, y)
    # proves that no sample was duplicated or dropped and that x/y stay paired.
    combined_order = np.lexsort((combined_y, combined_x))
    original_order = np.lexsort((dataset.y, dataset.x))
    np.testing.assert_array_equal(combined_x[combined_order], dataset.x[original_order])
    np.testing.assert_array_equal(combined_y[combined_order], dataset.y[original_order])


def test_split_is_balanced(config: AppConfig) -> None:
    settings = replace(config.dataset, num_samples=10001)
    dataset = generate_dataset(settings)

    sizes = [len(part) for part in split_dataset(dataset, 2, settings.seed)]

    assert sum(sizes) == 10001
    assert max(sizes) - min(sizes) <= 1


def test_single_worker_gets_entire_dataset(config: AppConfig) -> None:
    dataset = generate_dataset(config.dataset)

    parts = split_dataset(dataset, 1, config.dataset.seed)

    assert len(parts) == 1
    assert len(parts[0]) == len(dataset)
    np.testing.assert_array_equal(parts[0].x, dataset.x)
    np.testing.assert_array_equal(parts[0].y, dataset.y)


def test_build_worker_datasets_uses_configured_worker_ids(config: AppConfig) -> None:
    datasets = build_worker_datasets(config.dataset, config.workers.ids)

    assert list(datasets) == list(config.workers.ids)
    assert sum(len(part) for part in datasets.values()) == config.dataset.num_samples

    manual = split_dataset(
        generate_dataset(config.dataset), len(config.workers.ids), config.dataset.seed
    )
    for worker_id, expected in zip(config.workers.ids, manual):
        np.testing.assert_array_equal(datasets[worker_id].x, expected.x)
        np.testing.assert_array_equal(datasets[worker_id].y, expected.y)


def test_local_training_converges(config: AppConfig) -> None:
    dataset = generate_dataset(config.dataset)
    model = LinearModel(config.model.initial_weight, config.model.initial_bias)

    final_model, losses = fit_full_batch_local(
        model,
        dataset.x,
        dataset.y,
        config.model.learning_rate,
        config.training.num_rounds,
    )

    assert len(losses) == config.training.num_rounds + 1
    assert losses[-1] < losses[0] * 0.02
    assert all(
        later <= earlier + 1e-12 for earlier, later in zip(losses, losses[1:])
    )
    assert final_model.weights == pytest.approx(
        config.dataset.true_weight, abs=0.1
    )
    assert final_model.bias == pytest.approx(config.dataset.true_bias, abs=0.1)


def test_dataset_rejects_mismatched_arrays() -> None:
    with pytest.raises(ValueError, match="same length"):
        Dataset([1.0, 2.0], [1.0])
