"""Tests for structured per-round metrics (JSONL)."""

from __future__ import annotations

import json
import logging
import threading
import time
from pathlib import Path
from typing import Any, Callable

import pytest

from src.common.config import AppConfig, MetricsSettings
from src.server.metrics import MetricsError, MetricsWriter, load_metrics
from src.server.trainer import SynchronousTrainer


def make_writer(directory: Path, file_name: str = "rounds.jsonl") -> MetricsWriter:
    return MetricsWriter(
        MetricsSettings(enabled=True, directory=directory, file_name=file_name)
    )


def write_sample(writer: MetricsWriter, **overrides: Any) -> dict[str, Any]:
    values: dict[str, Any] = {
        "round_id": 1,
        "global_loss": 0.5,
        "weights": 1.25,
        "bias": -0.5,
        "elapsed_seconds": 0.01,
        "total_samples": 20,
        "worker_count": 2,
    }
    values.update(overrides)
    return writer.write_round(**values)


def run_in_thread(target: Callable[[], Any]) -> tuple[threading.Thread, dict[str, Any]]:
    box: dict[str, Any] = {}

    def wrapper() -> None:
        try:
            box["result"] = target()
        except BaseException as exc:  # noqa: BLE001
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


def submit(
    trainer: SynchronousTrainer,
    worker_id: str,
    *,
    grad_weights: float = 1.0,
    grad_bias: float = 2.0,
    sample_count: int = 10,
    local_loss: float = 0.5,
):
    return trainer.submit(
        worker_id=worker_id,
        round_id=0,
        grad_weights=grad_weights,
        grad_bias=grad_bias,
        sample_count=sample_count,
        local_loss=local_loss,
    )


def test_writer_writes_one_jsonl_record(tmp_path: Path) -> None:
    writer = make_writer(tmp_path)

    record = write_sample(writer)

    lines = writer.path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    payload = json.loads(lines[0])
    assert payload == record
    assert set(payload) == {
        "round_id",
        "global_loss",
        "weights",
        "bias",
        "elapsed_seconds",
        "total_samples",
        "worker_count",
    }
    assert load_metrics(writer.path) == [payload]


def test_new_writer_starts_a_fresh_file(tmp_path: Path) -> None:
    write_sample(make_writer(tmp_path), weights=1.0)
    second = make_writer(tmp_path)
    write_sample(second, weights=2.0)

    records = load_metrics(second.path)

    assert len(records) == 1
    assert records[0]["weights"] == pytest.approx(2.0)


def test_metrics_files_in_different_directories_are_isolated(
    tmp_path: Path,
) -> None:
    first = make_writer(tmp_path / "a")
    second = make_writer(tmp_path / "b")

    write_sample(first, weights=1.0)
    write_sample(second, weights=9.0)

    assert load_metrics(first.path)[0]["weights"] == pytest.approx(1.0)
    assert load_metrics(second.path)[0]["weights"] == pytest.approx(9.0)


def test_trainer_writes_metrics_after_each_round(
    config: AppConfig, tmp_path: Path
) -> None:
    writer = make_writer(tmp_path)
    trainer = SynchronousTrainer(config, metrics=writer)

    first_thread, first_box = run_in_thread(lambda: submit(trainer, "worker_1"))
    wait_until(lambda: trainer.status().submitted_worker_count == 1)
    second = submit(
        trainer, "worker_2", grad_weights=3.0, grad_bias=4.0, local_loss=1.5
    )
    first_thread.join(2.0)
    assert not first_thread.is_alive()
    assert "error" not in first_box
    assert second.success

    records = load_metrics(writer.path)
    assert len(records) == 1
    record = records[0]
    assert record["round_id"] == 1
    assert record["global_loss"] == pytest.approx(1.0)
    assert record["weights"] == pytest.approx(
        config.model.initial_weight - config.model.learning_rate * 2.0
    )
    assert record["bias"] == pytest.approx(
        config.model.initial_bias - config.model.learning_rate * 3.0
    )
    assert record["elapsed_seconds"] >= 0
    assert record["total_samples"] == 20
    assert record["worker_count"] == 2


def test_metrics_write_failure_does_not_fail_the_round(
    config: AppConfig,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.ERROR)
    writer = make_writer(tmp_path)
    trainer = SynchronousTrainer(config, metrics=writer)

    def fail_write(**kwargs: object) -> None:
        raise MetricsError("simulated metrics failure")

    monkeypatch.setattr(writer, "write_round", fail_write)

    first_thread, first_box = run_in_thread(lambda: submit(trainer, "worker_1"))
    wait_until(lambda: trainer.status().submitted_worker_count == 1)
    second = submit(trainer, "worker_2", grad_weights=3.0, grad_bias=4.0)
    first_thread.join(2.0)
    assert not first_thread.is_alive()
    assert "error" not in first_box

    assert second.success
    assert first_box["result"].success
    assert trainer.status().round_id == 1
    assert "metrics write failed" in caplog.text.lower()


_INVALID_RECORDS = [
    "not json",
    json.dumps({"round_id": 1}),
    json.dumps(
        {
            "round_id": 1,
            "global_loss": 0.5,
            "weights": 1.0,
            "bias": 1.0,
            "elapsed_seconds": -1,
            "total_samples": 10,
            "worker_count": 2,
        }
    ),
    json.dumps(
        {
            "round_id": 1,
            "global_loss": 0.5,
            "weights": 1.0,
            "bias": 1.0,
            "elapsed_seconds": 0.1,
            "total_samples": 0,
            "worker_count": 2,
        }
    ),
]


@pytest.mark.parametrize("content", _INVALID_RECORDS)
def test_load_metrics_rejects_invalid_records(
    tmp_path: Path, content: str
) -> None:
    path = tmp_path / "rounds.jsonl"
    path.write_text(content + "\n", encoding="utf-8")

    with pytest.raises(MetricsError):
        load_metrics(path)
