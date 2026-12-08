"""Independent synchronous-barrier tests against SynchronousTrainer.

These tests drive the trainer directly from multiple threads (no gRPC, no
processes), so the barrier invariants are verified on their own:

* no update before every expected worker has submitted;
* exactly one update per round;
* concurrent submissions complete without deadlock;
* duplicates are idempotent and never counted twice;
* invalid rounds / timing out does not silently update parameters.
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import replace
from typing import Any, Callable

import pytest

from src.common.config import AppConfig
from src.server.trainer import InvalidSubmissionError, SynchronousTrainer


def make_trainer(
    config: AppConfig,
    *,
    barrier_timeout: float = 5.0,
    num_rounds: int | None = None,
) -> SynchronousTrainer:
    updated = replace(
        config, barrier=replace(config.barrier, timeout_seconds=barrier_timeout)
    )
    if num_rounds is not None:
        updated = replace(updated, training=replace(updated.training, num_rounds=num_rounds))
    return SynchronousTrainer(updated)


def submit(
    trainer: SynchronousTrainer,
    worker_id: str,
    *,
    round_id: int = 0,
    grad_weights: float = 1.0,
    grad_bias: float = 2.0,
    sample_count: int = 10,
    local_loss: float = 0.5,
):
    return trainer.submit(
        worker_id=worker_id,
        round_id=round_id,
        grad_weights=grad_weights,
        grad_bias=grad_bias,
        sample_count=sample_count,
        local_loss=local_loss,
    )


def run_in_thread(target: Callable[[], Any]) -> tuple[threading.Thread, dict[str, Any]]:
    box: dict[str, Any] = {}

    def wrapper() -> None:
        try:
            box["result"] = target()
        except BaseException as exc:  # noqa: BLE001 - surfaced through the box
            box["error"] = exc

    thread = threading.Thread(target=wrapper, daemon=True)
    thread.start()
    return thread, box


def wait_until(predicate: Callable[[], bool], timeout: float = 2.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.005)
    raise AssertionError("condition was not met before the timeout")


def test_single_submission_does_not_update_parameters(config: AppConfig) -> None:
    trainer = make_trainer(config)
    before = trainer.snapshot()

    thread, box = run_in_thread(
        lambda: submit(trainer, "worker_1", grad_weights=1.0, grad_bias=2.0)
    )
    wait_until(lambda: trainer.status().submitted_worker_count == 1)

    status = trainer.status()
    assert status.round_id == 0
    assert status.weights == pytest.approx(before.weights)
    assert status.bias == pytest.approx(before.bias)

    second = submit(trainer, "worker_2", grad_weights=3.0, grad_bias=4.0)
    thread.join(2.0)
    assert not thread.is_alive(), "worker_1 was not released by the barrier"
    assert "error" not in box

    first = box["result"]
    assert first.success and second.success
    assert first.completed_round == second.completed_round == 1
    assert first.weights == pytest.approx(second.weights)
    assert first.bias == pytest.approx(second.bias)

    expected_weights = before.weights - config.model.learning_rate * 2.0
    expected_bias = before.bias - config.model.learning_rate * 3.0
    final = trainer.snapshot()
    assert final.round_id == 1
    assert final.weights == pytest.approx(expected_weights)
    assert final.bias == pytest.approx(expected_bias)


def test_single_worker_round_completes_with_one_submission(
    config: AppConfig,
) -> None:
    """A one-worker configuration must complete a round immediately."""
    single = replace(
        config, workers=replace(config.workers, ids=("worker_1",))
    )
    trainer = SynchronousTrainer(single)
    before = trainer.snapshot()

    result = submit(
        trainer,
        "worker_1",
        grad_weights=1.0,
        grad_bias=2.0,
        sample_count=100,
    )

    assert result.success
    assert result.completed_round == 1
    assert result.weights == pytest.approx(
        before.weights - config.model.learning_rate * 1.0
    )
    assert result.bias == pytest.approx(
        before.bias - config.model.learning_rate * 2.0
    )
    status = trainer.status()
    assert status.expected_worker_count == 1
    assert status.round_id == 1
    assert status.submitted_worker_count == 0


def test_concurrent_submissions_update_exactly_once(config: AppConfig) -> None:
    trainer = make_trainer(config)
    before = trainer.snapshot()
    gate = threading.Barrier(2)

    def worker(wid: str, grad_weights: float, grad_bias: float):
        gate.wait(timeout=5.0)
        return submit(trainer, wid, grad_weights=grad_weights, grad_bias=grad_bias)

    thread_a, box_a = run_in_thread(lambda: worker("worker_1", 1.0, 2.0))
    thread_b, box_b = run_in_thread(lambda: worker("worker_2", 3.0, 4.0))

    thread_a.join(5.0)
    thread_b.join(5.0)
    assert not thread_a.is_alive() and not thread_b.is_alive()
    assert "error" not in box_a and "error" not in box_b

    result_a = box_a["result"]
    result_b = box_b["result"]
    assert result_a.success and result_b.success
    assert result_a.completed_round == result_b.completed_round == 1
    assert result_a.weights == pytest.approx(result_b.weights)

    status = trainer.status()
    assert status.round_id == 1
    assert status.submitted_worker_count == 0
    assert status.weights == pytest.approx(
        before.weights - config.model.learning_rate * 2.0
    )
    assert status.bias == pytest.approx(
        before.bias - config.model.learning_rate * 3.0
    )


def test_duplicate_submission_is_idempotent(config: AppConfig) -> None:
    trainer = make_trainer(config)
    before = trainer.snapshot()

    first_thread, first_box = run_in_thread(
        lambda: submit(trainer, "worker_1", grad_weights=1.0, grad_bias=2.0)
    )
    wait_until(lambda: trainer.status().submitted_worker_count == 1)

    # A duplicate with different values must be ignored, not accumulated. It
    # must also stay blocked until the round resolves; the event proves the
    # thread entered submit, and join(0.1) proves it has not returned early.
    entered = threading.Event()

    def duplicate_submit():
        entered.set()
        return submit(trainer, "worker_1", grad_weights=100.0, grad_bias=200.0)

    duplicate_thread, duplicate_box = run_in_thread(duplicate_submit)
    assert entered.wait(2.0), "duplicate submission thread did not start"
    duplicate_thread.join(0.1)
    assert duplicate_thread.is_alive(), (
        "duplicate submission returned before the round completed"
    )
    assert trainer.status().submitted_worker_count == 1

    second = submit(trainer, "worker_2", grad_weights=3.0, grad_bias=4.0)
    first_thread.join(2.0)
    duplicate_thread.join(2.0)
    assert not first_thread.is_alive() and not duplicate_thread.is_alive()
    assert "error" not in first_box and "error" not in duplicate_box

    assert first_box["result"].success
    assert duplicate_box["result"].success
    assert second.success

    expected_weights = before.weights - config.model.learning_rate * 2.0
    expected_bias = before.bias - config.model.learning_rate * 3.0
    status = trainer.status()
    assert status.round_id == 1
    assert status.weights == pytest.approx(expected_weights)
    assert status.bias == pytest.approx(expected_bias)

    # A duplicate arriving after the round closed returns the recorded result
    # and still does not update anything.
    late_duplicate = submit(trainer, "worker_1", round_id=0, grad_weights=50.0)
    assert late_duplicate.success
    assert late_duplicate.completed_round == 1
    assert late_duplicate.weights == pytest.approx(expected_weights)
    assert trainer.status().round_id == 1


def test_wrong_round_is_rejected_without_state_change(config: AppConfig) -> None:
    trainer = make_trainer(config)
    before = trainer.snapshot()

    for bad_round in (1, 99, -1):
        result = submit(trainer, "worker_1", round_id=bad_round)
        assert result.success is False
        assert "round" in result.error.lower()

    status = trainer.status()
    assert status.round_id == 0
    assert status.submitted_worker_count == 0
    assert status.training_failed is False
    assert status.weights == pytest.approx(before.weights)
    assert status.bias == pytest.approx(before.bias)


def test_barrier_timeout_marks_training_failed_without_update(
    config: AppConfig, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.ERROR)
    trainer = make_trainer(config, barrier_timeout=0.2)
    before = trainer.snapshot()

    started = time.monotonic()
    result = submit(trainer, "worker_1")
    elapsed = time.monotonic() - started

    assert elapsed >= 0.15
    assert result.success is False
    assert "barrier timeout" in result.error.lower()

    status = trainer.status()
    assert status.round_id == 0
    assert status.weights == pytest.approx(before.weights)
    assert status.bias == pytest.approx(before.bias)
    assert status.training_failed is True
    assert "barrier timeout" in status.error.lower()

    # Failure is terminal: no later worker can complete the round.
    second = submit(trainer, "worker_2", grad_weights=3.0, grad_bias=4.0)
    assert second.success is False
    assert "training failed" in second.error.lower()
    assert trainer.status().round_id == 0

    # The failure is also recorded in the training log (PROJECT_SPEC.md 8.1).
    assert "training failed" in caplog.text.lower()
    assert "barrier timeout" in caplog.text.lower()


def test_uneven_sample_counts_are_weighted_in_the_update(
    config: AppConfig,
) -> None:
    trainer = make_trainer(config)
    before = trainer.snapshot()

    thread, box = run_in_thread(
        lambda: submit(
            trainer,
            "worker_1",
            grad_weights=1.0,
            grad_bias=2.0,
            sample_count=10,
            local_loss=0.5,
        )
    )
    wait_until(lambda: trainer.status().submitted_worker_count == 1)
    second = submit(
        trainer,
        "worker_2",
        grad_weights=3.0,
        grad_bias=4.0,
        sample_count=30,
        local_loss=1.5,
    )
    thread.join(2.0)
    assert not thread.is_alive()
    assert "error" not in box
    assert second.success

    final = trainer.snapshot()
    assert final.weights == pytest.approx(
        before.weights - config.model.learning_rate * 2.5
    )
    assert final.bias == pytest.approx(
        before.bias - config.model.learning_rate * 3.5
    )
    assert trainer.last_global_loss == pytest.approx(1.25)


def test_rounds_do_not_mix_gradients(config: AppConfig) -> None:
    trainer = make_trainer(config, num_rounds=2)

    first_thread, first_box = run_in_thread(
        lambda: submit(trainer, "worker_1", grad_weights=1.0, grad_bias=2.0)
    )
    wait_until(lambda: trainer.status().submitted_worker_count == 1)
    assert submit(trainer, "worker_2", grad_weights=3.0, grad_bias=4.0).success
    first_thread.join(2.0)
    assert not first_thread.is_alive() and "error" not in first_box

    round_one = trainer.snapshot()
    assert round_one.round_id == 1
    assert trainer.status().submitted_worker_count == 0

    second_thread, second_box = run_in_thread(
        lambda: submit(
            trainer, "worker_1", round_id=1, grad_weights=10.0, grad_bias=20.0
        )
    )
    wait_until(lambda: trainer.status().submitted_worker_count == 1)
    # Worker 1's new-round submission must not change the parameters yet.
    assert trainer.snapshot().weights == pytest.approx(round_one.weights)

    assert submit(
        trainer, "worker_2", round_id=1, grad_weights=30.0, grad_bias=40.0
    ).success
    second_thread.join(2.0)
    assert not second_thread.is_alive() and "error" not in second_box

    final = trainer.snapshot()
    assert final.round_id == 2
    assert final.weights == pytest.approx(
        round_one.weights - config.model.learning_rate * 20.0
    )
    assert final.bias == pytest.approx(
        round_one.bias - config.model.learning_rate * 30.0
    )


def test_training_completes_after_configured_rounds(config: AppConfig) -> None:
    trainer = make_trainer(config, num_rounds=1)

    thread, box = run_in_thread(lambda: submit(trainer, "worker_1"))
    wait_until(lambda: trainer.status().submitted_worker_count == 1)
    assert submit(trainer, "worker_2", grad_weights=3.0, grad_bias=4.0).success
    thread.join(2.0)
    assert not thread.is_alive() and "error" not in box

    status = trainer.status()
    assert status.round_id == 1
    assert status.training_complete is True
    assert status.training_failed is False

    too_late = submit(trainer, "worker_1", round_id=1)
    assert too_late.success is False
    assert "complete" in too_late.error.lower()

    # Duplicates of the final round remain idempotent.
    duplicate = submit(trainer, "worker_1", round_id=0)
    assert duplicate.success
    assert duplicate.completed_round == 1
    assert trainer.status().round_id == 1


@pytest.mark.parametrize(
    "overrides",
    [
        {"worker_id": "ghost"},
        {"sample_count": 0},
        {"sample_count": -5},
        {"grad_weights": float("nan")},
        {"grad_bias": float("inf")},
        {"local_loss": float("nan")},
    ],
)
def test_malformed_submissions_raise(
    config: AppConfig, overrides: dict[str, object]
) -> None:
    trainer = make_trainer(config)
    before = trainer.snapshot()
    kwargs: dict[str, object] = {
        "worker_id": "worker_1",
        "round_id": 0,
        "grad_weights": 1.0,
        "grad_bias": 2.0,
        "sample_count": 10,
        "local_loss": 0.5,
    }
    kwargs.update(overrides)

    with pytest.raises(InvalidSubmissionError):
        trainer.submit(**kwargs)

    status = trainer.status()
    assert status.round_id == 0
    assert status.submitted_worker_count == 0
    assert status.training_failed is False
    assert status.weights == pytest.approx(before.weights)
    assert status.bias == pytest.approx(before.bias)
