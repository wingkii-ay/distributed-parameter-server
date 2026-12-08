"""End-to-end recovery test: PS shutdown, restart, checkpoint restore, resume."""

from __future__ import annotations

import json
import re
import socket
import subprocess
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.common.config import load_config
from src.worker.local_dataset import generate_dataset
from src.worker.model import LinearModel, fit_full_batch_local


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def test_restart_restores_round_and_continues_training(tmp_path: Path) -> None:
    base = json.loads(
        (PROJECT_ROOT / "config" / "config.json").read_text(encoding="utf-8")
    )
    base["server"]["port"] = _free_port()
    base["logging"]["dir"] = str(tmp_path / "base_logs")
    base["checkpoint"]["dir"] = str(tmp_path / "base_checkpoints")
    base["workers"]["startup_timeout_seconds"] = 20
    base["barrier"]["timeout_seconds"] = 10

    config_path = tmp_path / "config.json"
    config_path.write_text(
        json.dumps(base, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    work_dir = tmp_path / "recovery"

    completed = subprocess.run(
        [
            sys.executable,
            str(PROJECT_ROOT / "scripts" / "run_recovery_test.py"),
            "--config",
            str(config_path),
            "--work-dir",
            str(work_dir),
            "--rounds-first",
            "10",
            "--rounds-total",
            "20",
        ],
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
        timeout=240,
    )

    assert completed.returncode == 0, completed.stdout + completed.stderr
    summaries = re.findall(
        r"^RECOVERY_SUMMARY (\{.*\})$", completed.stdout, flags=re.MULTILINE
    )
    assert len(summaries) == 1, completed.stdout
    summary = json.loads(summaries[0])

    assert summary["phase1_snapshot"]["round_id"] == 10
    assert summary["phase2_snapshot"]["round_id"] == 20
    assert summary["resumed_from_round"] == 10

    snapshot = json.loads(
        (work_dir / "checkpoints" / "latest.json").read_text(encoding="utf-8")
    )
    assert snapshot["round_id"] == 20
    assert snapshot["weights"] == pytest.approx(
        summary["phase2_snapshot"]["weights"], abs=1e-12
    )
    assert snapshot["bias"] == pytest.approx(
        summary["phase2_snapshot"]["bias"], abs=1e-12
    )

    # Independent reference: the resumed run must match uninterrupted
    # full-batch training for the same number of rounds.
    config = load_config(config_path)
    dataset = generate_dataset(config.dataset)
    reference, _ = fit_full_batch_local(
        LinearModel(config.model.initial_weight, config.model.initial_bias),
        dataset.x,
        dataset.y,
        config.model.learning_rate,
        summary["rounds_total"],
    )
    assert snapshot["weights"] == pytest.approx(reference.weights, abs=1e-6)
    assert snapshot["bias"] == pytest.approx(reference.bias, abs=1e-6)

    # Phase 1 / phase 2 share one dedicated checkpoint directory, isolated
    # from the base configuration's checkpoint directory.
    phase1_config = json.loads(
        (work_dir / "phase1_config.json").read_text(encoding="utf-8")
    )
    phase2_config = json.loads(
        (work_dir / "phase2_config.json").read_text(encoding="utf-8")
    )
    assert phase1_config["checkpoint"]["dir"] == phase2_config["checkpoint"]["dir"]
    assert phase1_config["checkpoint"]["dir"] == str(work_dir / "checkpoints")
    assert phase1_config["checkpoint"]["dir"] != base["checkpoint"]["dir"]

    # Both workers actually resumed from the restored round, not from 0.
    for worker_id in base["workers"]["ids"]:
        worker_log = (work_dir / "logs" / f"{worker_id}.log").read_text(
            encoding="utf-8"
        )
        assert "starting at round 10 with" in worker_log

    # The PS log retains checkpoint save, restore and per-round information.
    server_log = (work_dir / "logs" / "server.log").read_text(encoding="utf-8")
    assert "no checkpoint" in server_log
    assert "restored checkpoint" in server_log
    assert "round_id=10" in server_log
    assert "checkpoint saved" in server_log
    assert "global_loss=" in server_log

    # Metrics files are per phase and continue at the restored round id.
    phase1_metrics = [
        json.loads(line)
        for line in (work_dir / "metrics" / "metrics_phase1.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    phase2_metrics = [
        json.loads(line)
        for line in (work_dir / "metrics" / "metrics_phase2.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    assert [record["round_id"] for record in phase1_metrics] == list(range(1, 11))
    assert [record["round_id"] for record in phase2_metrics] == list(range(11, 21))
    assert phase2_metrics[-1]["weights"] == pytest.approx(
        snapshot["weights"], abs=1e-12
    )
    assert phase2_metrics[-1]["bias"] == pytest.approx(
        snapshot["bias"], abs=1e-12
    )
    assert all(record["worker_count"] == 2 for record in phase2_metrics)
