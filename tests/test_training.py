"""End-to-end test: one Parameter Server process + two independent workers.

This test launches ``scripts/run_training.py`` against a temporary config, so
the PS, worker_1 and worker_2 all run as separate OS processes. The final
parameters must match single-process full-batch gradient descent on the same
dataset, because sample-weighted synchronous aggregation is mathematically
equivalent to a full-data gradient step.
"""

from __future__ import annotations

import json
import re
import socket
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.common.config import load_config
from src.server.metrics import load_metrics
from src.worker.local_dataset import generate_dataset
from src.worker.model import LinearModel, fit_full_batch_local


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def test_two_worker_processes_complete_training(tmp_path: Path) -> None:
    base = json.loads(
        (PROJECT_ROOT / "config" / "config.json").read_text(encoding="utf-8")
    )
    base["server"]["port"] = _free_port()
    base["logging"]["dir"] = str(tmp_path / "logs")
    base["checkpoint"]["dir"] = str(tmp_path / "checkpoints")
    base["metrics"] = {
        "enabled": True,
        "dir": str(tmp_path / "metrics"),
        "file_name": "rounds.jsonl",
    }
    base["workers"]["startup_timeout_seconds"] = 20
    base["barrier"]["timeout_seconds"] = 10

    config_path = tmp_path / "config.json"
    config_path.write_text(
        json.dumps(base, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    completed = subprocess.run(
        [
            sys.executable,
            str(PROJECT_ROOT / "scripts" / "run_training.py"),
            "--config",
            str(config_path),
        ],
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
        timeout=180,
    )

    assert completed.returncode == 0, completed.stdout + completed.stderr
    summaries = re.findall(
        r"^TRAINING_SUMMARY (\{.*\})$", completed.stdout, flags=re.MULTILINE
    )
    assert len(summaries) == 1, completed.stdout
    summary = json.loads(summaries[0])

    assert summary["training_complete"] is True
    assert summary["training_failed"] is False
    assert summary["round_id"] == base["training"]["num_rounds"]

    config = load_config(config_path)
    dataset = generate_dataset(config.dataset)
    local_model, local_losses = fit_full_batch_local(
        LinearModel(config.model.initial_weight, config.model.initial_bias),
        dataset.x,
        dataset.y,
        config.model.learning_rate,
        config.training.num_rounds,
    )

    assert summary["weights"] == pytest.approx(local_model.weights, abs=1e-6)
    assert summary["bias"] == pytest.approx(local_model.bias, abs=1e-6)

    # The final round was persisted with parameters and round id together.
    snapshot_path = tmp_path / "checkpoints" / "latest.json"
    assert snapshot_path.is_file()
    snapshot = json.loads(snapshot_path.read_text(encoding="utf-8"))
    assert snapshot["round_id"] == base["training"]["num_rounds"]
    assert snapshot["weights"] == pytest.approx(summary["weights"], abs=1e-12)
    assert snapshot["bias"] == pytest.approx(summary["bias"], abs=1e-12)
    assert snapshot["learning_rate"] == pytest.approx(
        base["model"]["learning_rate"]
    )
    datetime.fromisoformat(snapshot["timestamp"])

    # Structured per-round metrics: one row per completed round, traced to the
    # same final state as the checkpoint.
    metrics_path = tmp_path / "metrics" / "rounds.jsonl"
    records = load_metrics(metrics_path)
    assert len(records) == config.training.num_rounds
    assert [record["round_id"] for record in records] == list(
        range(1, config.training.num_rounds + 1)
    )
    assert all(record["elapsed_seconds"] >= 0 for record in records)
    assert records[-1]["weights"] == pytest.approx(summary["weights"], abs=1e-12)
    assert records[-1]["bias"] == pytest.approx(summary["bias"], abs=1e-12)
    assert records[-1]["total_samples"] == config.dataset.num_samples
    assert records[-1]["worker_count"] == len(config.workers.ids)

    initial_loss = LinearModel(
        config.model.initial_weight, config.model.initial_bias
    ).loss(dataset.x, dataset.y)
    assert records[0]["global_loss"] == pytest.approx(initial_loss, abs=1e-9)
    previous_model = LinearModel(records[-2]["weights"], records[-2]["bias"])
    assert records[-1]["global_loss"] == pytest.approx(
        previous_model.loss(dataset.x, dataset.y), abs=1e-9
    )
    final_loss = LinearModel(summary["weights"], summary["bias"]).loss(
        dataset.x, dataset.y
    )
    assert final_loss == pytest.approx(local_losses[-1], abs=1e-9)

    # The server log keeps per-round aggregation details, global loss and
    # checkpoint writes for experiment analysis (PROJECT_SPEC.md 8.1).
    server_log = (Path(config.logging.directory) / "server.log").read_text(
        encoding="utf-8"
    )
    last_round = config.training.num_rounds - 1
    assert f"round {last_round} completed" in server_log
    assert "global_loss=" in server_log
    assert "checkpoint saved" in server_log

    # Both independent worker processes produced their own per-round log.
    for worker_id in config.workers.ids:
        log_path = Path(config.logging.directory) / f"{worker_id}.log"
        assert log_path.is_file()
        log_text = log_path.read_text(encoding="utf-8")
        assert f"round {last_round} done" in log_text
        assert "local_loss=" in log_text
        assert "grad=(" in log_text
        assert "training complete" in log_text


def test_run_training_cli_single_worker_with_checkpoint_override(
    tmp_path: Path,
) -> None:
    """The documented single-worker command and checkpoint override work."""
    base = json.loads(
        (PROJECT_ROOT / "config" / "config.json").read_text(encoding="utf-8")
    )
    base["server"]["port"] = _free_port()
    base["logging"]["dir"] = str(tmp_path / "logs")
    base["checkpoint"]["dir"] = str(tmp_path / "base_checkpoints")
    base["metrics"] = {
        "enabled": True,
        "dir": str(tmp_path / "metrics"),
        "file_name": "rounds.jsonl",
    }
    base["workers"]["startup_timeout_seconds"] = 20
    base["barrier"]["timeout_seconds"] = 10
    base["training"]["num_rounds"] = 10
    config_path = tmp_path / "config.json"
    config_path.write_text(
        json.dumps(base, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    override_checkpoints = tmp_path / "override_checkpoints"

    completed = subprocess.run(
        [
            sys.executable,
            str(PROJECT_ROOT / "scripts" / "run_training.py"),
            "--config",
            str(config_path),
            "--worker-count",
            "1",
            "--checkpoint-dir",
            str(override_checkpoints),
        ],
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
        timeout=180,
    )

    assert completed.returncode == 0, completed.stdout + completed.stderr
    summaries = re.findall(
        r"^TRAINING_SUMMARY (\{.*\})$", completed.stdout, flags=re.MULTILINE
    )
    assert len(summaries) == 1, completed.stdout
    summary = json.loads(summaries[0])
    assert summary["worker_count"] == 1
    assert summary["round_id"] == 10
    assert summary["training_complete"] is True
    assert summary["training_failed"] is False

    config = load_config(config_path)
    dataset = generate_dataset(config.dataset)
    reference, _ = fit_full_batch_local(
        LinearModel(config.model.initial_weight, config.model.initial_bias),
        dataset.x,
        dataset.y,
        config.model.learning_rate,
        10,
    )
    assert summary["weights"] == pytest.approx(reference.weights, abs=1e-6)
    assert summary["bias"] == pytest.approx(reference.bias, abs=1e-6)

    # The override directory received the checkpoint; the base directory did not.
    assert (override_checkpoints / "latest.json").is_file()
    assert not (tmp_path / "base_checkpoints" / "latest.json").exists()

    records = load_metrics(tmp_path / "metrics" / "rounds.jsonl")
    assert len(records) == 10
    assert all(
        record["worker_count"] == 1
        and record["total_samples"] == config.dataset.num_samples
        for record in records
    )

    logs = Path(config.logging.directory)
    assert (logs / "worker_1.log").is_file()
    assert not (logs / "worker_2.log").exists()
