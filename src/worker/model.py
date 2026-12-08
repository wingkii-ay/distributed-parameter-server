"""Linear-regression model, loss and gradient computation.

Implements the formulas from PROJECT_SPEC.md section 4:

    y_hat = w * x + b
    L      = 1 / (2m) * sum_i (w * x_i + b - y_i)^2
    dL/dw  = 1 / m    * sum_i (w * x_i + b - y_i) * x_i
    dL/db  = 1 / m    * sum_i (w * x_i + b - y_i)

NumPy is used only for the array arithmetic; the loss and gradient definitions
are implemented here rather than delegated to a training framework.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def _as_arrays(x: object, y: object) -> tuple[np.ndarray, np.ndarray]:
    x_array = np.asarray(x, dtype=np.float64).reshape(-1)
    y_array = np.asarray(y, dtype=np.float64).reshape(-1)
    if x_array.size != y_array.size:
        raise ValueError(
            f"x and y must have the same length ({x_array.size} != {y_array.size})"
        )
    if x_array.size == 0:
        raise ValueError("x and y must not be empty")
    return x_array, y_array


@dataclass(frozen=True)
class LinearModel:
    """The global model parameters theta = (weights, bias)."""

    weights: float
    bias: float

    def predict(self, x: object) -> np.ndarray:
        return float(self.weights) * np.asarray(x, dtype=np.float64) + float(self.bias)

    def loss(self, x: object, y: object) -> float:
        x_array, y_array = _as_arrays(x, y)
        residual = self.predict(x_array) - y_array
        return float(np.sum(residual * residual) / (2.0 * x_array.size))

    def gradients(self, x: object, y: object) -> tuple[float, float]:
        """Return the mean gradients (dL/dw, dL/db) over the given samples."""
        x_array, y_array = _as_arrays(x, y)
        residual = self.predict(x_array) - y_array
        count = float(x_array.size)
        grad_weights = float(np.sum(residual * x_array) / count)
        grad_bias = float(np.sum(residual) / count)
        return grad_weights, grad_bias

    def updated(
        self, grad_weights: float, grad_bias: float, learning_rate: float
    ) -> "LinearModel":
        if learning_rate <= 0:
            raise ValueError("learning_rate must be > 0")
        return LinearModel(
            weights=float(self.weights - learning_rate * grad_weights),
            bias=float(self.bias - learning_rate * grad_bias),
        )


def fit_full_batch_local(
    model: LinearModel,
    x: object,
    y: object,
    learning_rate: float,
    num_rounds: int,
) -> tuple[LinearModel, list[float]]:
    """Run local full-batch gradient descent.

    This helper validates the stage-2 loss/gradient implementation and the
    single-worker convergence requirement. Distributed training in stage 3
    goes through the Parameter Server instead of calling it.
    """
    x_array, y_array = _as_arrays(x, y)
    if learning_rate <= 0:
        raise ValueError("learning_rate must be > 0")
    if num_rounds < 1:
        raise ValueError("num_rounds must be >= 1")

    current = model
    losses = [current.loss(x_array, y_array)]
    for _ in range(num_rounds):
        grad_weights, grad_bias = current.gradients(x_array, y_array)
        current = current.updated(grad_weights, grad_bias, learning_rate)
        losses.append(current.loss(x_array, y_array))
    return current, losses
