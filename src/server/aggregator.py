"""Sample-weighted gradient and loss aggregation (PROJECT_SPEC.md 4.3, 16.1).

    g = sum_i (m_i * g_i) / sum_i m_i
    L = sum_i (m_i * L_i) / sum_i m_i
    theta <- theta - eta * g

These functions are deliberately pure so that the aggregation rules can be
tested independently from the gRPC/barrier machinery.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass


@dataclass(frozen=True)
class WorkerGradient:
    """One worker's contribution for a single round."""

    worker_id: str
    grad_weights: float
    grad_bias: float
    sample_count: int
    local_loss: float


@dataclass(frozen=True)
class AggregatedUpdate:
    """The sample-weighted average of all worker contributions in a round."""

    grad_weights: float
    grad_bias: float
    global_loss: float
    total_samples: int


def _require_finite(name: str, value: float) -> None:
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite, got {value!r}")


def validate_gradient(gradient: WorkerGradient) -> None:
    if not gradient.worker_id:
        raise ValueError("worker_id must not be empty")
    if isinstance(gradient.sample_count, bool) or not isinstance(
        gradient.sample_count, int
    ):
        raise ValueError("sample_count must be an integer")
    if gradient.sample_count <= 0:
        raise ValueError("sample_count must be > 0")
    _require_finite("grad_weights", gradient.grad_weights)
    _require_finite("grad_bias", gradient.grad_bias)
    _require_finite("local_loss", gradient.local_loss)


def aggregate(submissions: Iterable[WorkerGradient]) -> AggregatedUpdate:
    """Compute the sample-weighted mean gradient and loss."""
    items = list(submissions)
    if not items:
        raise ValueError("at least one worker gradient is required")

    seen: set[str] = set()
    total_samples = 0
    weighted_weights = 0.0
    weighted_bias = 0.0
    weighted_loss = 0.0
    for item in items:
        validate_gradient(item)
        if item.worker_id in seen:
            raise ValueError(f"duplicate worker gradient: {item.worker_id!r}")
        seen.add(item.worker_id)
        total_samples += item.sample_count
        weighted_weights += item.sample_count * item.grad_weights
        weighted_bias += item.sample_count * item.grad_bias
        weighted_loss += item.sample_count * item.local_loss

    return AggregatedUpdate(
        grad_weights=weighted_weights / total_samples,
        grad_bias=weighted_bias / total_samples,
        global_loss=weighted_loss / total_samples,
        total_samples=total_samples,
    )


def apply_update(
    weights: float,
    bias: float,
    update: AggregatedUpdate,
    learning_rate: float,
) -> tuple[float, float]:
    """Apply one gradient-descent step and return the new (weights, bias)."""
    if not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("learning_rate must be a finite value > 0")
    _require_finite("weights", weights)
    _require_finite("bias", bias)
    return (
        weights - learning_rate * update.grad_weights,
        bias - learning_rate * update.grad_bias,
    )
