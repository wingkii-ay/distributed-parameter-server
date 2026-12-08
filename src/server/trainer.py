"""Synchronous SGD trainer and gradient barrier.

Implements the barrier semantics from PROJECT_SPEC.md 4.5 and the decisions in
section 16:

* the parameters are only updated after every expected worker has submitted
  exactly one gradient for the current round;
* a worker's duplicate submission never contributes a second time;
* gradients from different rounds are never mixed;
* if the barrier times out, the round is not applied and training is marked
  failed (no automatic retry or worker re-join).

All state is guarded by a single ``threading.Condition`` (which owns a lock).
Submitting threads wait on the condition; the thread that records the last
required gradient performs aggregation and parameter update, then wakes all
waiters with the new state.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass

from src.common.config import AppConfig
from src.server.aggregator import WorkerGradient, aggregate, apply_update, validate_gradient
from src.server.checkpoint import CheckpointError, CheckpointManager
from src.server.metrics import MetricsError, MetricsWriter

LOGGER = logging.getLogger(__name__)


class InvalidSubmissionError(ValueError):
    """Raised for malformed submissions (unknown worker, bad sample count, ...)."""


@dataclass(frozen=True)
class ModelSnapshot:
    weights: float
    bias: float
    round_id: int
    learning_rate: float


@dataclass(frozen=True)
class TrainingStatus:
    round_id: int
    submitted_worker_count: int
    expected_worker_count: int
    weights: float
    bias: float
    training_complete: bool
    training_failed: bool
    error: str


@dataclass(frozen=True)
class SubmitResult:
    success: bool
    completed_round: int
    weights: float
    bias: float
    error: str


@dataclass(frozen=True)
class CompletedRound:
    """Immutable record of one applied round, used for idempotent duplicates."""

    round_index: int  # the 0-based round that was trained
    completed_round: int  # round_index + 1, i.e. the new round_id
    weights: float
    bias: float
    global_loss: float
    total_samples: int
    submitters: frozenset[str]


class SynchronousTrainer:
    def __init__(
        self,
        config: AppConfig,
        clock: Callable[[], float] = time.monotonic,
        checkpoint: CheckpointManager | None = None,
        metrics: MetricsWriter | None = None,
    ) -> None:
        self._worker_ids = frozenset(config.workers.ids)
        if not self._worker_ids:
            raise ValueError("at least one worker must be configured")
        self._expected_workers = len(self._worker_ids)
        self._barrier_timeout = config.barrier.timeout_seconds
        self._num_rounds = config.training.num_rounds
        self._learning_rate = config.model.learning_rate
        self._clock = clock

        self._condition = threading.Condition()
        self._weights = float(config.model.initial_weight)
        self._bias = float(config.model.initial_bias)
        self._round_id = 0
        self._submissions: dict[str, WorkerGradient] = {}
        self._barrier_started_at: float | None = None
        self._completed_rounds: dict[int, CompletedRound] = {}
        self._last_global_loss: float | None = None
        self._failed = False
        self._failure_reason = ""
        self._checkpoint = checkpoint
        self._metrics = metrics
        self._last_metrics_time = time.perf_counter()

        if checkpoint is not None:
            restored = checkpoint.load()
            if restored is None:
                LOGGER.info(
                    "no checkpoint at %s; starting from the configured "
                    "initial parameters",
                    checkpoint.path,
                )
            else:
                # Parameters and the matching round id are restored together;
                # restoring only the parameters would desynchronise the
                # barrier from the workers.
                self._weights = restored.weights
                self._bias = restored.bias
                self._round_id = restored.round_id
                self._learning_rate = restored.learning_rate
                LOGGER.info(
                    "restored checkpoint %s: round_id=%d weights=%.6f "
                    "bias=%.6f learning_rate=%.6f timestamp=%s",
                    checkpoint.path,
                    restored.round_id,
                    restored.weights,
                    restored.bias,
                    restored.learning_rate,
                    restored.timestamp.isoformat(),
                )

    # ------------------------------------------------------------------ reads

    def snapshot(self) -> ModelSnapshot:
        with self._condition:
            return ModelSnapshot(
                weights=self._weights,
                bias=self._bias,
                round_id=self._round_id,
                learning_rate=self._learning_rate,
            )

    def status(self) -> TrainingStatus:
        with self._condition:
            return TrainingStatus(
                round_id=self._round_id,
                submitted_worker_count=len(self._submissions),
                expected_worker_count=self._expected_workers,
                weights=self._weights,
                bias=self._bias,
                training_complete=self._is_complete_locked(),
                training_failed=self._failed,
                error=self._failure_reason,
            )

    @property
    def last_global_loss(self) -> float | None:
        with self._condition:
            return self._last_global_loss

    # -------------------------------------------------------------- submission

    def submit(
        self,
        *,
        worker_id: str,
        round_id: int,
        grad_weights: float,
        grad_bias: float,
        sample_count: int,
        local_loss: float,
    ) -> SubmitResult:
        """Submit one worker gradient and block until the round resolves.

        Raised ``InvalidSubmissionError`` means the request itself is malformed
        (unknown worker, non-positive sample count, non-finite numbers). Round
        or training-state problems are reported via ``SubmitResult.error``.
        """
        if worker_id not in self._worker_ids:
            raise InvalidSubmissionError(f"unknown worker_id: {worker_id!r}")
        gradient = WorkerGradient(
            worker_id=worker_id,
            grad_weights=grad_weights,
            grad_bias=grad_bias,
            sample_count=sample_count,
            local_loss=local_loss,
        )
        try:
            validate_gradient(gradient)
        except ValueError as exc:
            raise InvalidSubmissionError(str(exc)) from exc

        with self._condition:
            if self._failed:
                return self._failure_locked(
                    f"training failed: {self._failure_reason}"
                )

            # A duplicate of an already-applied round is idempotent: it returns
            # the recorded result and never updates the parameters again.
            if round_id < self._round_id:
                completed = self._completed_rounds.get(round_id)
                if completed is not None and worker_id in completed.submitters:
                    LOGGER.info(
                        "idempotent duplicate from %s for closed round %d; "
                        "returning round %d result",
                        worker_id,
                        round_id,
                        completed.completed_round,
                    )
                    return SubmitResult(
                        success=True,
                        completed_round=completed.completed_round,
                        weights=completed.weights,
                        bias=completed.bias,
                        error="",
                    )
                return self._failure_locked(
                    f"invalid round_id {round_id}: round is closed "
                    f"(current round {self._round_id})"
                )

            if round_id > self._round_id:
                if self._is_complete_locked():
                    return self._failure_locked(
                        "training is complete; no further rounds are accepted"
                    )
                return self._failure_locked(
                    f"invalid round_id {round_id}: current round is {self._round_id}"
                )

            if self._is_complete_locked():
                return self._failure_locked(
                    "training is complete; no further rounds are accepted"
                )

            now = self._clock()
            if (
                self._barrier_started_at is not None
                and now >= self._barrier_started_at + self._barrier_timeout
            ):
                reason = self._timeout_reason_locked(round_id)
                self._fail_locked(reason)
                return self._failure_locked(f"training failed: {reason}")

            if worker_id not in self._submissions:
                self._submissions[worker_id] = gradient
                if self._barrier_started_at is None:
                    self._barrier_started_at = now
                    LOGGER.info(
                        "round %d barrier started by %s (timeout %.1fs, "
                        "expected %d workers)",
                        round_id,
                        worker_id,
                        self._barrier_timeout,
                        self._expected_workers,
                    )
                else:
                    LOGGER.debug(
                        "round %d gradient received from %s (%d/%d)",
                        round_id,
                        worker_id,
                        len(self._submissions),
                        self._expected_workers,
                    )
                if len(self._submissions) == self._expected_workers:
                    return self._complete_round_locked()
            else:
                LOGGER.info(
                    "duplicate submission ignored: worker=%s round=%d "
                    "(already received this round)",
                    worker_id,
                    round_id,
                )

            # Not all gradients have arrived: wait for the round to complete,
            # for the barrier to time out, or for training to fail.
            deadline = self._barrier_started_at + self._barrier_timeout
            while True:
                if self._failed:
                    return self._failure_locked(
                        f"training failed: {self._failure_reason}"
                    )
                if self._round_id > round_id:
                    return SubmitResult(
                        success=True,
                        completed_round=self._round_id,
                        weights=self._weights,
                        bias=self._bias,
                        error="",
                    )
                remaining = deadline - self._clock()
                if remaining <= 0:
                    reason = self._timeout_reason_locked(round_id)
                    self._fail_locked(reason)
                    return self._failure_locked(f"training failed: {reason}")
                self._condition.wait(remaining)

    # ------------------------------------------------------------- internals

    def _complete_round_locked(self) -> SubmitResult:
        round_index = self._round_id
        old_weights = self._weights
        old_bias = self._bias

        update = aggregate(self._submissions.values())
        new_weights, new_bias = apply_update(
            self._weights, self._bias, update, self._learning_rate
        )

        # Persist before committing the new state: if the snapshot cannot be
        # written, this round is not applied and training fails explicitly.
        if self._checkpoint is not None:
            try:
                self._checkpoint.save(
                    round_id=round_index + 1,
                    weights=new_weights,
                    bias=new_bias,
                    learning_rate=self._learning_rate,
                )
            except CheckpointError as exc:
                reason = (
                    f"checkpoint save failed after round {round_index}: {exc}"
                )
                self._fail_locked(reason)
                return self._failure_locked(f"training failed: {reason}")
            LOGGER.info(
                "round %d checkpoint saved to %s (round_id=%d)",
                round_index,
                self._checkpoint.path,
                round_index + 1,
            )

        self._weights = new_weights
        self._bias = new_bias
        self._round_id += 1
        self._last_global_loss = update.global_loss

        completed = CompletedRound(
            round_index=round_index,
            completed_round=self._round_id,
            weights=new_weights,
            bias=new_bias,
            global_loss=update.global_loss,
            total_samples=update.total_samples,
            submitters=frozenset(self._submissions),
        )
        self._completed_rounds[round_index] = completed

        LOGGER.info(
            "round %d completed: workers=%s total_samples=%d "
            "grad=(%.6f, %.6f) global_loss=%.6f "
            "weights %.6f -> %.6f bias %.6f -> %.6f",
            round_index,
            ",".join(sorted(self._submissions)),
            update.total_samples,
            update.grad_weights,
            update.grad_bias,
            update.global_loss,
            old_weights,
            new_weights,
            old_bias,
            new_bias,
        )

        metrics_now = time.perf_counter()
        round_elapsed = metrics_now - self._last_metrics_time
        self._last_metrics_time = metrics_now
        if self._metrics is not None:
            try:
                self._metrics.write_round(
                    round_id=self._round_id,
                    global_loss=update.global_loss,
                    weights=new_weights,
                    bias=new_bias,
                    elapsed_seconds=round_elapsed,
                    total_samples=update.total_samples,
                    worker_count=len(completed.submitters),
                )
            except MetricsError as exc:
                # Metrics are auxiliary: never fail an otherwise valid round.
                LOGGER.error(
                    "round %d metrics write failed (training continues): %s",
                    round_index,
                    exc,
                )

        self._submissions.clear()
        self._barrier_started_at = None
        self._condition.notify_all()

        return SubmitResult(
            success=True,
            completed_round=self._round_id,
            weights=new_weights,
            bias=new_bias,
            error="",
        )

    def _timeout_reason_locked(self, round_id: int) -> str:
        return (
            f"barrier timeout after {self._barrier_timeout:.1f}s in round "
            f"{round_id}: received {len(self._submissions)}/"
            f"{self._expected_workers} gradients"
        )

    def _fail_locked(self, reason: str) -> None:
        if self._failed:
            return
        self._failed = True
        self._failure_reason = reason
        self._submissions.clear()
        self._barrier_started_at = None
        LOGGER.error("training failed: %s", reason)
        self._condition.notify_all()

    def _failure_locked(self, message: str) -> SubmitResult:
        return SubmitResult(
            success=False,
            completed_round=self._round_id,
            weights=self._weights,
            bias=self._bias,
            error=message,
        )

    def _is_complete_locked(self) -> bool:
        return self._round_id >= self._num_rounds
