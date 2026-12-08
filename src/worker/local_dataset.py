"""Deterministic synthetic dataset for linear regression and its worker splits.

The dataset is generated locally from a fixed seed (PROJECT_SPEC.md 7.1); it is
never downloaded. Splits are deterministic, disjoint and cover the whole
dataset (7.2), so the single-worker and dual-worker experiments train on
exactly the same data.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from src.common.config import DatasetSettings


class Dataset:
    """A pair of equally sized one-dimensional float64 arrays ``x`` and ``y``."""

    __slots__ = ("x", "y")

    def __init__(self, x: object, y: object) -> None:
        x_array = np.asarray(x, dtype=np.float64).reshape(-1)
        y_array = np.asarray(y, dtype=np.float64).reshape(-1)
        if x_array.size != y_array.size:
            raise ValueError(
                "x and y must have the same length "
                f"({x_array.size} != {y_array.size})"
            )
        if x_array.size == 0:
            raise ValueError("dataset must not be empty")
        self.x = x_array
        self.y = y_array

    def __len__(self) -> int:
        return int(self.x.size)

    def __repr__(self) -> str:
        return f"Dataset(n={len(self)})"


def _seed_sequences(seed: int) -> tuple[np.random.SeedSequence, np.random.SeedSequence]:
    """Derive independent sequences for data generation and splitting."""
    data_sequence, split_sequence = np.random.SeedSequence(seed).spawn(2)
    return data_sequence, split_sequence


def generate_dataset(settings: DatasetSettings) -> Dataset:
    """Generate ``y = true_weight * x + true_bias + noise`` from a fixed seed."""
    data_sequence, _ = _seed_sequences(settings.seed)
    rng = np.random.default_rng(data_sequence)
    x = rng.uniform(settings.x_min, settings.x_max, size=settings.num_samples)
    noise = rng.normal(0.0, settings.noise_std, size=settings.num_samples)
    y = settings.true_weight * x + settings.true_bias + noise
    return Dataset(x, y)


def split_dataset(
    dataset: Dataset, num_workers: int, seed: int
) -> list[Dataset]:
    """Split ``dataset`` into ``num_workers`` disjoint, balanced shards.

    NumPy's ``default_rng(seed)`` is not used directly: the split draws from a
    dedicated child sequence so that changing one part of the pipeline cannot
    silently reshuffle the data used by another.
    """
    if num_workers < 1:
        raise ValueError("num_workers must be >= 1")
    if num_workers > len(dataset):
        raise ValueError(
            f"cannot split {len(dataset)} samples across {num_workers} workers"
        )
    if num_workers == 1:
        return [dataset]

    _, split_sequence = _seed_sequences(seed)
    rng = np.random.default_rng(split_sequence)
    order = rng.permutation(len(dataset))

    base_size, remainder = divmod(len(dataset), num_workers)
    parts: list[Dataset] = []
    start = 0
    for index in range(num_workers):
        size = base_size + (1 if index < remainder else 0)
        indices = order[start : start + size]
        parts.append(Dataset(dataset.x[indices], dataset.y[indices]))
        start += size
    return parts


def build_worker_datasets(
    settings: DatasetSettings, worker_ids: Sequence[str]
) -> dict[str, Dataset]:
    """Regenerate the shared dataset and return one shard per worker id.

    Workers call this independently with the same configuration and therefore
    obtain identical shards without exchanging data over the network.
    """
    ids = tuple(worker_ids)
    if not ids:
        raise ValueError("worker_ids must not be empty")
    dataset = generate_dataset(settings)
    shards = split_dataset(dataset, len(ids), settings.seed)
    return dict(zip(ids, shards))
