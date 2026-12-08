"""Stage 4 tests: atomic checkpoints, validation, restore and continued training."""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import threading
import time
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import pytest

from src.common.config import AppConfig, CheckpointSettings
from src.server.checkpoint import CheckpointError, CheckpointManager
from src.server.parameter_server import create_server
from src.server.trainer import SynchronousTrainer

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def make_manager(directory: Path) -> CheckpointManager:
    return CheckpointManager(
        CheckpointSettings(enabled=True, directory=directory, file_name="latest.json")
    )


def valid_payload(**overrides: object) -> dict[str, object]:
    payload: dict[str, object] = {
        "round_id": 3,
        "weights": 1.5,
        "bias": -0.25,
        "learning_rate": 0.05,
        "timestamp": "2026-12-08T12:00:00+00:00",
    }
    payload.update(overrides)
    return payload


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


def test_save_writes_all_required_fields(tmp_path: Path) -> None:
    manager = make_manager(tmp_path / "nested" / "checkpoints")

    snapshot = manager.save(
        round_id=5, weights=1.25, bias=0.85, learning_rate=0.05
    )

    path = manager.path
    assert path.name == "latest.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert set(payload) == {
        "round_id",
        "weights",
        "bias",
        "learning_rate",
        "timestamp",
    }
    assert payload["round_id"] == 5
    assert payload["weights"] == pytest.approx(1.25)
    assert payload["bias"] == pytest.approx(0.85)
    assert payload["learning_rate"] == pytest.approx(0.05)
    assert datetime.fromisoformat(str(payload["timestamp"])).tzinfo is not None
    assert snapshot.round_id == 5

    # No temporary files are left behind.
    assert [entry.name for entry in path.parent.iterdir()] == ["latest.json"]


def test_load_returns_none_when_snapshot_is_missing(tmp_path: Path) -> None:
    assert make_manager(tmp_path).load() is None


def test_load_round_trip(tmp_path: Path) -> None:
    manager = make_manager(tmp_path)
    fixed_time = datetime(2026, 1, 2, 3, 4, 5, tzinfo=timezone.utc)
    manager.save(
        round_id=7,
        weights=-1.5,
        bias=2.25,
        learning_rate=0.03,
        timestamp=fixed_time,
    )

    restored = manager.load()

    assert restored is not None
    assert restored.round_id == 7
    assert restored.weights == pytest.approx(-1.5)
    assert restored.bias == pytest.approx(2.25)
    assert restored.learning_rate == pytest.approx(0.03)
    assert restored.timestamp == fixed_time


_INVALID_PAYLOADS: list[object] = [
    "{not json",
    [],
    {},
    {key: value for key, value in valid_payload().items() if key != "round_id"},
    {key: value for key, value in valid_payload().items() if key != "weights"},
    {key: value for key, value in valid_payload().items() if key != "bias"},
    {key: value for key, value in valid_payload().items() if key != "learning_rate"},
    {key: value for key, value in valid_payload().items() if key != "timestamp"},
    valid_payload(round_id=-1),
    valid_payload(round_id=True),
    valid_payload(round_id="3"),
    valid_payload(weights="1.5"),
    valid_payload(bias=None),
    valid_payload(learning_rate=0),
    valid_payload(learning_rate=-0.1),
    valid_payload(timestamp="not-a-timestamp"),
    valid_payload(timestamp=""),
    valid_payload(weights=float("nan")),
    valid_payload(bias=float("inf")),
]


@pytest.mark.parametrize("payload", _INVALID_PAYLOADS)
def test_corrupt_snapshot_is_rejected(tmp_path: Path, payload: object) -> None:
    path = tmp_path / "latest.json"
    if isinstance(payload, str):
        path.write_text(payload, encoding="utf-8")
    else:
        path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(CheckpointError):
        make_manager(tmp_path).load()


def test_replace_failure_keeps_previous_snapshot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manager = make_manager(tmp_path)
    manager.save(round_id=1, weights=1.0, bias=1.0, learning_rate=0.05)
    previous = manager.path.read_text(encoding="utf-8")

    def fail_replace(source: object, destination: object) -> None:
        raise OSError("simulated replace failure")

    monkeypatch.setattr("src.server.checkpoint.os.replace", fail_replace)

    with pytest.raises(CheckpointError):
        manager.save(round_id=2, weights=2.0, bias=2.0, learning_rate=0.05)

    assert manager.path.read_text(encoding="utf-8") == previous
    assert manager.load() is not None
    assert manager.load().round_id == 1
    assert [entry.name for entry in tmp_path.iterdir()] == ["latest.json"]


def test_transient_file_lock_is_retried(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manager = make_manager(tmp_path)
    manager.save(round_id=1, weights=1.0, bias=1.0, learning_rate=0.05)
    real_replace = os.replace
    attempts = {"count": 0}

    def flaky_replace(source: object, destination: object) -> None:
        attempts["count"] += 1
        if attempts["count"] < 3:
            raise PermissionError("simulated sharing violation")
        real_replace(source, destination)

    monkeypatch.setattr("src.server.checkpoint._REPLACE_BACKOFF_SECONDS", 0.001)
    monkeypatch.setattr("src.server.checkpoint.os.replace", flaky_replace)

    manager.save(round_id=2, weights=2.0, bias=2.0, learning_rate=0.05)

    assert attempts["count"] == 3
    restored = manager.load()
    assert restored is not None
    assert restored.round_id == 2
    assert [entry.name for entry in tmp_path.iterdir()] == ["latest.json"]


def test_incomplete_temp_file_is_not_treated_as_snapshot(tmp_path: Path) -> None:
    manager = make_manager(tmp_path)
    manager.save(round_id=4, weights=1.0, bias=1.0, learning_rate=0.05)
    # Simulate a writer that crashed after creating its temporary file.
    (tmp_path / ".latest.json.crashed.tmp").write_text(
        '{"round_id": 99,', encoding="utf-8"
    )

    restored = manager.load()

    assert restored is not None
    assert restored.round_id == 4


def test_checkpoint_directories_are_isolated(tmp_path: Path) -> None:
    experiment_a = make_manager(tmp_path / "experiment_a")
    experiment_b = make_manager(tmp_path / "experiment_b")

    experiment_a.save(round_id=1, weights=1.0, bias=1.0, learning_rate=0.05)
    experiment_b.save(round_id=9, weights=9.0, bias=9.0, learning_rate=0.05)

    restored_a = experiment_a.load()
    restored_b = experiment_b.load()
    assert restored_a is not None and restored_b is not None
    assert restored_a.round_id == 1
    assert restored_a.weights == pytest.approx(1.0)
    assert restored_b.round_id == 9
    assert restored_b.weights == pytest.approx(9.0)


def test_trainer_restores_round_id_and_parameters(
    config: AppConfig, tmp_path: Path
) -> None:
    manager = make_manager(tmp_path)
    manager.save(round_id=7, weights=1.23, bias=4.56, learning_rate=0.07)

    trainer = SynchronousTrainer(config, checkpoint=manager)
    snapshot = trainer.snapshot()

    assert snapshot.round_id == 7
    assert snapshot.weights == pytest.approx(1.23)
    assert snapshot.bias == pytest.approx(4.56)
    assert snapshot.learning_rate == pytest.approx(0.07)
    assert trainer.status().training_complete is False


def test_training_continues_from_restored_round(
    config: AppConfig, tmp_path: Path
) -> None:
    manager = make_manager(tmp_path)
    manager.save(
        round_id=7,
        weights=1.0,
        bias=2.0,
        learning_rate=config.model.learning_rate,
    )
    trainer = SynchronousTrainer(config, checkpoint=manager)

    first_thread, first_box = run_in_thread(
        lambda: submit(trainer, "worker_1", round_id=7)
    )
    wait_until(lambda: trainer.status().submitted_worker_count == 1)
    second = submit(trainer, "worker_2", round_id=7, grad_weights=3.0, grad_bias=4.0)
    first_thread.join(2.0)
    assert not first_thread.is_alive()
    assert "error" not in first_box

    assert second.success
    assert second.completed_round == 8
    assert first_box["result"].completed_round == 8

    final = trainer.snapshot()
    assert final.round_id == 8
    assert final.weights == pytest.approx(
        1.0 - config.model.learning_rate * 2.0
    )
    assert final.bias == pytest.approx(2.0 - config.model.learning_rate * 3.0)

    saved = manager.load()
    assert saved is not None
    assert saved.round_id == 8
    assert saved.weights == pytest.approx(final.weights)
    assert saved.bias == pytest.approx(final.bias)
    assert saved.learning_rate == pytest.approx(config.model.learning_rate)


def test_invalid_rounds_rejected_after_restore(
    config: AppConfig, tmp_path: Path
) -> None:
    """A restarted PS must reject stale/future rounds but accept its own round."""
    manager = make_manager(tmp_path)
    manager.save(
        round_id=5,
        weights=1.0,
        bias=2.0,
        learning_rate=config.model.learning_rate,
    )
    trainer = SynchronousTrainer(config, checkpoint=manager)
    before = trainer.snapshot()

    for bad_round in (0, 4, 6, 99, -1):
        result = submit(trainer, "worker_1", round_id=bad_round)
        assert result.success is False
        assert "round" in result.error.lower()

    status = trainer.status()
    assert status.round_id == 5
    assert status.weights == pytest.approx(before.weights)
    assert status.bias == pytest.approx(before.bias)
    assert status.submitted_worker_count == 0
    assert status.training_failed is False

    # The restored current round is still trainable, and it is saved as round 6.
    first_thread, first_box = run_in_thread(
        lambda: submit(trainer, "worker_1", round_id=5)
    )
    wait_until(lambda: trainer.status().submitted_worker_count == 1)
    second = submit(trainer, "worker_2", round_id=5, grad_weights=3.0, grad_bias=4.0)
    first_thread.join(2.0)
    assert not first_thread.is_alive()
    assert "error" not in first_box
    assert second.success
    assert second.completed_round == 6

    final = trainer.snapshot()
    assert final.round_id == 6
    assert final.weights == pytest.approx(
        1.0 - config.model.learning_rate * 2.0
    )
    assert final.bias == pytest.approx(2.0 - config.model.learning_rate * 3.0)
    saved = manager.load()
    assert saved is not None
    assert saved.round_id == 6


def test_checkpoint_write_failure_does_not_commit_round(
    config: AppConfig, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manager = make_manager(tmp_path)
    trainer = SynchronousTrainer(config, checkpoint=manager)
    before = trainer.snapshot()

    def fail_save(**kwargs: object) -> None:
        raise CheckpointError("simulated disk failure")

    monkeypatch.setattr(manager, "save", fail_save)

    first_thread, first_box = run_in_thread(lambda: submit(trainer, "worker_1"))
    wait_until(lambda: trainer.status().submitted_worker_count == 1)
    second = submit(trainer, "worker_2", grad_weights=3.0, grad_bias=4.0)
    first_thread.join(2.0)
    assert not first_thread.is_alive()
    assert "error" not in first_box

    assert second.success is False
    assert "checkpoint" in second.error.lower()
    assert first_box["result"].success is False

    status = trainer.status()
    assert status.round_id == 0
    assert status.weights == pytest.approx(before.weights)
    assert status.bias == pytest.approx(before.bias)
    assert status.training_failed is True
    assert "checkpoint" in status.error.lower()
    assert manager.path.exists() is False


def test_corrupt_checkpoint_prevents_server_start(
    config: AppConfig, tmp_path: Path
) -> None:
    manager = make_manager(tmp_path)
    manager.path.write_text('{"round_id": 1,', encoding="utf-8")
    server_config = replace(
        config,
        server=replace(config.server, port=0),
        checkpoint=CheckpointSettings(
            enabled=True, directory=tmp_path, file_name="latest.json"
        ),
    )

    with pytest.raises(CheckpointError):
        create_server(server_config)


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def test_server_process_exits_with_corrupt_checkpoint(tmp_path: Path) -> None:
    base = json.loads(
        (PROJECT_ROOT / "config" / "config.json").read_text(encoding="utf-8")
    )
    checkpoint_dir = tmp_path / "checkpoints"
    checkpoint_dir.mkdir()
    (checkpoint_dir / "latest.json").write_text("{broken", encoding="utf-8")

    base["server"]["port"] = _free_port()
    base["logging"]["dir"] = str(tmp_path / "logs")
    base["checkpoint"]["dir"] = str(checkpoint_dir)
    base["metrics"] = {
        "enabled": False,
        "dir": str(tmp_path / "metrics"),
        "file_name": "rounds.jsonl",
    }
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(base), encoding="utf-8")

    completed = subprocess.run(
        [
            sys.executable,
            str(PROJECT_ROOT / "scripts" / "start_server.py"),
            "--config",
            str(config_path),
        ],
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
        timeout=30,
    )

    assert completed.returncode == 2
    output = (completed.stdout + completed.stderr).lower()
    assert "invalid checkpoint" in output
    assert "cannot start parameter server" in output

    # The failure is also retained in the PS log file, not only on stdout.
    log_text = (tmp_path / "logs" / "server.log").read_text(
        encoding="utf-8"
    ).lower()
    assert "cannot start parameter server" in log_text
    assert "invalid checkpoint" in log_text
