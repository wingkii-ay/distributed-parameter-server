#!/usr/bin/env python
"""End-to-end checkpoint recovery test using real OS processes.

Phase 1
    start PS + workers, train from scratch to ``--rounds-first`` rounds, stop PS.

Phase 2
    start a brand-new PS process (it loads ``latest.json``), start workers again,
    and continue training up to ``--rounds-total`` rounds.

Every phase goes through ``scripts/run_training.py``, so the PS and both
workers are separate processes. The final parameters are compared with a local
full-batch reference computed from the same dataset and learning rate.
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import shutil
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.common.config import DEFAULT_CONFIG_PATH, ConfigError, load_config
from src.common.logger import setup_logging
from src.server.checkpoint import CheckpointManager
from src.worker.local_dataset import generate_dataset
from src.worker.model import LinearModel, fit_full_batch_local

LOGGER = logging.getLogger(__name__)
SUMMARY_PATTERN = re.compile(r"^TRAINING_SUMMARY (\{.*\})$", re.MULTILINE)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Verify checkpoint save, PS restart and training resume."
    )
    parser.add_argument(
        "--config", default=str(DEFAULT_CONFIG_PATH), help="base config.json"
    )
    parser.add_argument(
        "--work-dir",
        default=str(PROJECT_ROOT / "checkpoints" / "recovery_test"),
        help="dedicated directory for phase configs, logs and checkpoints",
    )
    parser.add_argument(
        "--rounds-first", type=int, default=20, help="rounds before the restart"
    )
    parser.add_argument(
        "--rounds-total",
        type=int,
        default=40,
        help="rounds after resuming (must exceed --rounds-first)",
    )
    return parser.parse_args(argv)


def prepare_work_dir(work_dir: Path) -> None:
    # This directory belongs exclusively to the recovery test; recreating it
    # guarantees phase 1 starts from a fresh checkpoint.
    if work_dir.exists():
        LOGGER.info("cleaning previous recovery-test directory %s", work_dir)
        shutil.rmtree(work_dir)
    (work_dir / "logs").mkdir(parents=True)
    (work_dir / "checkpoints").mkdir(parents=True)
    (work_dir / "metrics").mkdir(parents=True)


def write_phase_config(
    base_config_path: Path,
    work_dir: Path,
    num_rounds: int,
    name: str,
    metrics_file: str,
) -> Path:
    data = json.loads(base_config_path.read_text(encoding="utf-8"))
    data["training"]["num_rounds"] = num_rounds
    data["checkpoint"] = {
        "enabled": True,
        "dir": str(work_dir / "checkpoints"),
        "file_name": "latest.json",
    }
    data["metrics"] = {
        "enabled": True,
        "dir": str(work_dir / "metrics"),
        "file_name": metrics_file,
    }
    data["logging"]["dir"] = str(work_dir / "logs")
    path = work_dir / name
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return path


def run_training_phase(config_path: Path, num_rounds: int) -> dict[str, object]:
    timeout = 120.0 + 2.0 * num_rounds
    LOGGER.info("running training phase with %d rounds", num_rounds)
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
        timeout=timeout,
    )
    if completed.returncode != 0:
        LOGGER.error(
            "training phase failed with exit code %d\n--- stdout tail ---\n%s\n"
            "--- stderr tail ---\n%s",
            completed.returncode,
            completed.stdout[-4000:],
            completed.stderr[-4000:],
        )
        raise RuntimeError(
            f"training phase failed with exit code {completed.returncode}"
        )

    summaries = SUMMARY_PATTERN.findall(completed.stdout)
    if len(summaries) != 1:
        raise RuntimeError(
            f"expected exactly one TRAINING_SUMMARY line, got {len(summaries)}"
        )
    return json.loads(summaries[0])


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.rounds_first < 1 or args.rounds_total <= args.rounds_first:
        print(
            "--rounds-first must be >= 1 and --rounds-total must be larger",
            file=sys.stderr,
        )
        return 2

    try:
        config = load_config(args.config)
    except ConfigError as exc:
        print(f"configuration error: {exc}", file=sys.stderr)
        return 2

    base_config_path = Path(args.config).resolve()
    work_dir = Path(args.work_dir).resolve()
    try:
        prepare_work_dir(work_dir)
    except OSError as exc:
        print(f"cannot prepare work directory {work_dir}: {exc}", file=sys.stderr)
        return 2

    setup_logging(
        config.logging.level, work_dir / "logs", "recovery_test.log"
    )
    phase1_config = write_phase_config(
        base_config_path,
        work_dir,
        args.rounds_first,
        "phase1_config.json",
        "metrics_phase1.jsonl",
    )
    phase2_config = write_phase_config(
        base_config_path,
        work_dir,
        args.rounds_total,
        "phase2_config.json",
        "metrics_phase2.jsonl",
    )

    checkpoint = CheckpointManager(load_config(phase1_config).checkpoint)

    try:
        LOGGER.info(
            "phase 1: fresh training from round 0 to round %d", args.rounds_first
        )
        summary1 = run_training_phase(phase1_config, args.rounds_first)
        snapshot1 = checkpoint.load()
        _require(snapshot1 is not None, "phase 1 did not write a checkpoint")
        _require(
            summary1["round_id"] == args.rounds_first,
            f"phase 1 ended at round {summary1['round_id']}, "
            f"expected {args.rounds_first}",
        )
        _require(
            snapshot1.round_id == args.rounds_first,
            f"phase 1 snapshot round_id is {snapshot1.round_id}, "
            f"expected {args.rounds_first}",
        )
        _require(
            not summary1["training_failed"],
            f"phase 1 training failed: {summary1['error']}",
        )
        LOGGER.info(
            "phase 1 checkpoint: round_id=%d weights=%.6f bias=%.6f",
            snapshot1.round_id,
            snapshot1.weights,
            snapshot1.bias,
        )
        LOGGER.info("phase 1 Parameter Server stopped")

        LOGGER.info(
            "phase 2: restarting PS from %s and continuing to round %d",
            checkpoint.path,
            args.rounds_total,
        )
        summary2 = run_training_phase(phase2_config, args.rounds_total)
        snapshot2 = checkpoint.load()
        _require(snapshot2 is not None, "phase 2 did not write a checkpoint")
        _require(
            summary2["round_id"] == args.rounds_total,
            f"phase 2 ended at round {summary2['round_id']}, "
            f"expected {args.rounds_total}",
        )
        _require(
            snapshot2.round_id == args.rounds_total,
            f"phase 2 snapshot round_id is {snapshot2.round_id}, "
            f"expected {args.rounds_total}",
        )
        _require(
            not summary2["training_failed"],
            f"phase 2 training failed: {summary2['error']}",
        )
        _require(
            bool(summary2["training_complete"]),
            "phase 2 did not report training_complete",
        )

        for worker_id in config.workers.ids:
            log_path = work_dir / "logs" / f"{worker_id}.log"
            _require(log_path.is_file(), f"missing worker log {log_path}")
            _require(
                f"starting at round {args.rounds_first} with" in log_path.read_text(
                    encoding="utf-8"
                ),
                f"{worker_id} did not resume from round {args.rounds_first}",
            )

        dataset = generate_dataset(config.dataset)
        reference, _ = fit_full_batch_local(
            LinearModel(config.model.initial_weight, config.model.initial_bias),
            dataset.x,
            dataset.y,
            config.model.learning_rate,
            args.rounds_total,
        )
        _require(
            abs(snapshot2.weights - reference.weights) < 1e-6,
            f"resumed weights {snapshot2.weights} != reference {reference.weights}",
        )
        _require(
            abs(snapshot2.bias - reference.bias) < 1e-6,
            f"resumed bias {snapshot2.bias} != reference {reference.bias}",
        )

        result = {
            "rounds_first": args.rounds_first,
            "rounds_total": args.rounds_total,
            "phase1_snapshot": {
                "round_id": snapshot1.round_id,
                "weights": snapshot1.weights,
                "bias": snapshot1.bias,
            },
            "phase2_snapshot": {
                "round_id": snapshot2.round_id,
                "weights": snapshot2.weights,
                "bias": snapshot2.bias,
            },
            "reference": {
                "weights": reference.weights,
                "bias": reference.bias,
            },
            "checkpoint_path": str(checkpoint.path),
            "resumed_from_round": args.rounds_first,
        }
        print("RECOVERY_SUMMARY " + json.dumps(result, ensure_ascii=False))
        return 0
    except (RuntimeError, OSError, subprocess.TimeoutExpired) as exc:
        LOGGER.error("recovery test failed: %s", exc)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
