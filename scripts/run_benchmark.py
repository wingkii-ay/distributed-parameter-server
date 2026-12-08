#!/usr/bin/env python
"""Run the single-worker vs two-worker benchmark experiments.

For every run this script writes a derived config that changes only the worker
list and the output paths. Each run gets a fresh checkpoint directory and its
own JSONL metrics file, so no run can restore another run's snapshot.

Formal runs are interleaved (single, two, single, two, ...) to reduce temporal
bias. Optional warm-up runs are executed first and excluded from all statistics.

Outputs (under ``results/benchmark_<UTC timestamp>/`` by default):
    metrics_single_worker_run_N.jsonl
    metrics_two_workers_run_N.jsonl
    runs/<config>/run_N/{config.json, logs/, checkpoints/, run_training.log}
    summary.json, summary.csv, figures/

Stable copies are also written to ``results/benchmark_summary.json``,
``results/benchmark_summary.csv`` and ``results/figures/``.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import math
import os
import platform
import re
import socket
import statistics
import subprocess
import sys
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.common.config import DEFAULT_CONFIG_PATH, AppConfig, ConfigError, load_config
from src.common.logger import setup_logging
from src.experiments.plotting import create_figures
from src.server.metrics import load_metrics
from src.worker.local_dataset import generate_dataset
from src.worker.model import LinearModel

LOGGER = logging.getLogger(__name__)
SUMMARY_PATTERN = re.compile(r"^TRAINING_SUMMARY (\{.*\})$", re.MULTILINE)
CONFIG_ORDER = ("single_worker", "two_workers")
CONFIG_LABELS = {"single_worker": "Single worker", "two_workers": "Two workers"}

CORRECTNESS_TOLERANCE = 1e-6
TIMING_DEFINITIONS = {
    "training_seconds": (
        "worker driver process start -> all worker processes exit; includes "
        "worker process startup, excludes Parameter Server startup/shutdown"
    ),
    "end_to_end_seconds": (
        "run_training.py process start -> exit; includes PS and worker startup, "
        "training, status query and shutdown"
    ),
    "first_round_seconds": (
        "PS perf_counter interval from trainer start to round-1 completion; "
        "includes Parameter Server readiness and worker process startup"
    ),
    "steady_state_seconds": (
        "sum of per-round PS intervals for rounds 2..N; excludes the "
        "first-round startup"
    ),
    "mean_round_seconds": (
        "mean per-round PS interval for rounds 2..N; includes worker compute, "
        "RPC, barrier, aggregation and the per-round checkpoint fsync"
    ),
}


class BenchmarkError(RuntimeError):
    pass


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run single-worker vs two-worker benchmark experiments."
    )
    parser.add_argument(
        "--config", default=str(DEFAULT_CONFIG_PATH), help="base config.json"
    )
    parser.add_argument(
        "--runs",
        type=int,
        default=5,
        help="formal runs per configuration (>= 5)",
    )
    parser.add_argument(
        "--warmup-runs",
        type=int,
        default=1,
        help="warm-up runs per configuration, excluded from results",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="output directory (default: results/benchmark_<UTC timestamp>)",
    )
    return parser.parse_args(argv)


def _free_port(host: str) -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind((host, 0))
        return int(sock.getsockname()[1])


def _relative(path: Path) -> str:
    try:
        return path.relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return str(path)


def _close(left: float, right: float) -> bool:
    return math.isclose(left, right, rel_tol=1e-12, abs_tol=1e-12)


def _validate_experiment_config(config: AppConfig) -> None:
    checks = [
        ("dataset.num_samples", config.dataset.num_samples, 10000),
        ("dataset.seed", config.dataset.seed, 42),
        ("dataset.noise_std", config.dataset.noise_std, 0.5),
        ("model.learning_rate", config.model.learning_rate, 0.05),
        ("model.initial_weight", config.model.initial_weight, 0.0),
        ("model.initial_bias", config.model.initial_bias, 0.0),
        ("training.num_rounds", config.training.num_rounds, 100),
    ]
    problems = []
    for name, actual, expected in checks:
        if isinstance(expected, int):
            matches = actual == expected
        else:
            matches = math.isclose(actual, expected, rel_tol=0, abs_tol=1e-12)
        if not matches:
            problems.append(f"{name}={actual!r} (expected {expected!r})")
    if problems:
        raise BenchmarkError(
            "base configuration does not match the experiment conditions: "
            + "; ".join(problems)
        )
    if len(config.workers.ids) != 2:
        raise BenchmarkError(
            "base configuration must define exactly two workers, got "
            f"{list(config.workers.ids)}"
        )


def _prepare_output_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    for name in ("runs", "warmup", "summary.json", "summary.csv"):
        if (path / name).exists():
            raise BenchmarkError(
                f"output directory already contains {name!r}; choose a new "
                "--output-dir"
            )
    if any(path.glob("metrics_*.jsonl")):
        raise BenchmarkError(
            "output directory already contains benchmark metrics files; choose "
            "a new --output-dir"
        )
    (path / "logs").mkdir()


def _write_run_config(
    base_data: dict,
    run_dir: Path,
    worker_ids: list[str],
    host: str,
    metrics_path: Path | None,
) -> Path:
    data = json.loads(json.dumps(base_data))
    data["workers"]["ids"] = list(worker_ids)
    data["server"]["host"] = host
    data["server"]["port"] = _free_port(host)
    data["checkpoint"] = {
        "enabled": True,
        "dir": str(run_dir / "checkpoints"),
        "file_name": "latest.json",
    }
    if metrics_path is None:
        data["metrics"] = {
            "enabled": False,
            "dir": str(run_dir / "metrics"),
            "file_name": "rounds.jsonl",
        }
    else:
        data["metrics"] = {
            "enabled": True,
            "dir": str(metrics_path.parent),
            "file_name": metrics_path.name,
        }
    data["logging"]["dir"] = str(run_dir / "logs")

    run_dir.mkdir(parents=True, exist_ok=False)
    config_path = run_dir / "config.json"
    config_path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return config_path


def _run_training(
    config_path: Path, run_dir: Path, timeout_seconds: float
) -> tuple[dict, float]:
    output_path = run_dir / "run_training.log"
    started = time.perf_counter()
    with output_path.open("w", encoding="utf-8") as handle:
        completed = subprocess.run(
            [
                sys.executable,
                str(PROJECT_ROOT / "scripts" / "run_training.py"),
                "--config",
                str(config_path),
            ],
            cwd=str(PROJECT_ROOT),
            stdout=handle,
            stderr=subprocess.STDOUT,
            timeout=timeout_seconds,
        )
    end_to_end_seconds = time.perf_counter() - started
    text = output_path.read_text(encoding="utf-8", errors="replace")
    if completed.returncode != 0:
        raise BenchmarkError(
            f"training failed for {config_path} (exit {completed.returncode})\n"
            f"--- log tail ---\n{text[-3000:]}"
        )
    summaries = SUMMARY_PATTERN.findall(text)
    if len(summaries) != 1:
        raise BenchmarkError(
            f"expected one TRAINING_SUMMARY line, got {len(summaries)} in "
            f"{output_path}"
        )
    return json.loads(summaries[0]), end_to_end_seconds


def _validate_run(
    summary: dict,
    metrics: list[dict],
    expected_rounds: int,
    expected_workers: int,
    expected_samples: int,
    run_dir: Path,
) -> None:
    if summary.get("training_failed"):
        raise BenchmarkError(
            f"training reported failure: {summary.get('error')!r}"
        )
    if not summary.get("training_complete"):
        raise BenchmarkError("training did not report completion")
    if summary.get("round_id") != expected_rounds:
        raise BenchmarkError(
            f"completed {summary.get('round_id')} rounds, expected "
            f"{expected_rounds}"
        )
    if summary.get("worker_count") != expected_workers:
        raise BenchmarkError(
            f"summary worker_count={summary.get('worker_count')!r}, expected "
            f"{expected_workers}"
        )
    if len(metrics) != expected_rounds:
        raise BenchmarkError(
            f"metrics has {len(metrics)} rows, expected {expected_rounds}"
        )
    if [row["round_id"] for row in metrics] != list(
        range(1, expected_rounds + 1)
    ):
        raise BenchmarkError("metrics round ids are not 1..N in order")
    for row in metrics:
        if row["worker_count"] != expected_workers:
            raise BenchmarkError(
                f"round {row['round_id']} has worker_count "
                f"{row['worker_count']}, expected {expected_workers}"
            )
        if row["total_samples"] != expected_samples:
            raise BenchmarkError(
                f"round {row['round_id']} saw {row['total_samples']} samples, "
                f"expected {expected_samples}"
            )

    last = metrics[-1]
    if not _close(last["weights"], summary["weights"]):
        raise BenchmarkError("last metrics weights do not match the summary")
    if not _close(last["bias"], summary["bias"]):
        raise BenchmarkError("last metrics bias does not match the summary")

    server_log = (run_dir / "logs" / "server.log").read_text(encoding="utf-8")
    if "restored checkpoint" in server_log:
        raise BenchmarkError(f"run restored a checkpoint: {run_dir}")
    if "no checkpoint" not in server_log:
        raise BenchmarkError(f"run did not start from a fresh checkpoint: {run_dir}")

    snapshot = json.loads(
        (run_dir / "checkpoints" / "latest.json").read_text(encoding="utf-8")
    )
    if snapshot["round_id"] != expected_rounds:
        raise BenchmarkError(
            f"checkpoint round_id={snapshot['round_id']}, expected "
            f"{expected_rounds}"
        )
    if not _close(snapshot["weights"], summary["weights"]):
        raise BenchmarkError("checkpoint weights do not match the summary")


def _stats(values: list[float]) -> dict[str, float | int]:
    mean = statistics.fmean(values)
    std = statistics.stdev(values) if len(values) > 1 else 0.0
    return {
        "mean": mean,
        "std": std,
        "min": min(values),
        "max": max(values),
        "n": len(values),
    }


def _loss_curve(series: list[list[float]], rounds: int) -> dict[str, list]:
    means = [
        statistics.fmean(run[round_index] for run in series)
        for round_index in range(rounds)
    ]
    stds = [
        statistics.stdev([run[round_index] for run in series])
        if len(series) > 1
        else 0.0
        for round_index in range(rounds)
    ]
    return {"rounds": list(range(1, rounds + 1)), "mean": means, "std": stds}


def _aggregate(
    records: list[dict], loss_series: list[list[float]], rounds: int
) -> dict:
    return {
        "training_seconds": _stats([r["training_seconds"] for r in records]),
        "end_to_end_seconds": _stats([r["end_to_end_seconds"] for r in records]),
        "first_round_seconds": _stats([r["first_round_seconds"] for r in records]),
        "steady_state_seconds": _stats(
            [r["steady_state_seconds"] for r in records]
        ),
        "mean_round_seconds": _stats(
            [r["mean_round_seconds"] for r in records]
        ),
        "final_loss": _stats([r["final_loss"] for r in records]),
        "last_recorded_global_loss": _stats(
            [r["last_recorded_global_loss"] for r in records]
        ),
        "weights": _stats([r["weights"] for r in records]),
        "bias": _stats([r["bias"] for r in records]),
        "loss_curve": _loss_curve(loss_series, rounds),
    }


def _time_compare(single: dict, two: dict) -> dict[str, float]:
    difference = two["mean"] - single["mean"]
    return {
        "single_mean": single["mean"],
        "two_mean": two["mean"],
        "difference_seconds": difference,
        "ratio_two_over_single": two["mean"] / single["mean"],
        "percent_change": difference / single["mean"] * 100.0,
    }


def _run_warmups(
    base_data: dict,
    base_config: AppConfig,
    output_dir: Path,
    host: str,
    counts: dict[str, int],
    warmup_runs: int,
) -> None:
    for run_index in range(1, warmup_runs + 1):
        for label in CONFIG_ORDER:
            run_dir = output_dir / "warmup" / label / f"run_{run_index}"
            config_path = _write_run_config(
                base_data, run_dir, _worker_ids(base_config, label), host, None
            )
            summary, _ = _run_training(
                config_path, run_dir, _timeout(base_config)
            )
            if summary.get("training_failed") or not summary.get("training_complete"):
                raise BenchmarkError(f"warm-up failed: {run_dir}")
            if summary.get("round_id") != base_config.training.num_rounds:
                raise BenchmarkError(f"warm-up ended early: {run_dir}")
            if summary.get("worker_count") != counts[label]:
                raise BenchmarkError(f"warm-up worker_count mismatch: {run_dir}")
            if not (run_dir / "checkpoints" / "latest.json").is_file():
                raise BenchmarkError(f"warm-up checkpoint missing: {run_dir}")
            LOGGER.info(
                "warm-up %d/%d %s complete", run_index, warmup_runs, label
            )


def _worker_ids(config: AppConfig, label: str) -> list[str]:
    ids = list(config.workers.ids)
    return [ids[0]] if label == "single_worker" else ids[:2]


def _timeout(config: AppConfig) -> float:
    # Generous upper bound; a healthy run takes seconds.
    return (
        config.workers.startup_timeout_seconds
        + config.barrier.timeout_seconds
        + 2.0 * config.training.num_rounds
        + 120.0
    )


def _write_csv(path: Path, summary: dict) -> None:
    fields = [
        "config",
        "worker_count",
        "run",
        "training_seconds",
        "end_to_end_seconds",
        "first_round_seconds",
        "steady_state_seconds",
        "mean_round_seconds",
        "final_round",
        "final_loss",
        "last_recorded_global_loss",
        "weights",
        "bias",
        "training_complete",
        "training_failed",
        "metrics_path",
        "checkpoint_path",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for label in CONFIG_ORDER:
            for record in summary["configs"][label]["runs"]:
                writer.writerow({field: record[field] for field in fields})


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.runs < 5:
        print("--runs must be >= 5", file=sys.stderr)
        return 2
    if args.warmup_runs < 0:
        print("--warmup-runs must be >= 0", file=sys.stderr)
        return 2

    try:
        config = load_config(args.config)
        _validate_experiment_config(config)
    except (ConfigError, BenchmarkError) as exc:
        print(f"configuration error: {exc}", file=sys.stderr)
        return 2

    base_path = Path(args.config).resolve()
    base_data = json.loads(base_path.read_text(encoding="utf-8"))
    if args.output_dir:
        output_dir = Path(args.output_dir).resolve()
    else:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        output_dir = PROJECT_ROOT / "results" / f"benchmark_{stamp}"

    try:
        _prepare_output_dir(output_dir)
    except (BenchmarkError, OSError) as exc:
        print(f"output directory error: {exc}", file=sys.stderr)
        return 2

    setup_logging(
        config.logging.level, output_dir / "logs", "benchmark.log"
    )
    LOGGER.info("output directory: %s", output_dir)
    LOGGER.info(
        "experiment: %d formal runs per config, %d warm-up runs, workers=%s",
        args.runs,
        args.warmup_runs,
        list(config.workers.ids),
    )

    counts = {"single_worker": 1, "two_workers": 2}
    dataset = generate_dataset(config.dataset)
    metrics_series: dict[str, list[list[float]]] = {
        label: [] for label in CONFIG_ORDER
    }
    formal_records: dict[str, list[dict]] = {label: [] for label in CONFIG_ORDER}

    try:
        _run_warmups(
            base_data,
            config,
            output_dir,
            config.server.host,
            counts,
            args.warmup_runs,
        )

        for run_index in range(1, args.runs + 1):
            for label in CONFIG_ORDER:
                worker_ids = _worker_ids(config, label)
                run_dir = output_dir / "runs" / label / f"run_{run_index}"
                metrics_path = (
                    output_dir / f"metrics_{label}_run_{run_index}.jsonl"
                )
                config_path = _write_run_config(
                    base_data,
                    run_dir,
                    worker_ids,
                    config.server.host,
                    metrics_path,
                )
                LOGGER.info(
                    "formal run %d/%d: %s", run_index, args.runs, label
                )
                summary, end_to_end_seconds = _run_training(
                    config_path,
                    run_dir,
                    _timeout(config),
                )
                metrics = load_metrics(metrics_path)
                _validate_run(
                    summary,
                    metrics,
                    config.training.num_rounds,
                    counts[label],
                    config.dataset.num_samples,
                    run_dir,
                )

                final_loss = LinearModel(
                    summary["weights"], summary["bias"]
                ).loss(dataset.x, dataset.y)
                round_elapsed = [
                    row["elapsed_seconds"] for row in metrics
                ]
                steady_rounds = round_elapsed[1:] or round_elapsed[:1]
                record = {
                    "config": label,
                    "worker_count": counts[label],
                    "run": run_index,
                    "training_seconds": summary["training_seconds"],
                    "end_to_end_seconds": end_to_end_seconds,
                    "first_round_seconds": round_elapsed[0],
                    "steady_state_seconds": sum(steady_rounds),
                    "mean_round_seconds": statistics.fmean(steady_rounds),
                    "final_round": summary["round_id"],
                    "final_loss": final_loss,
                    "last_recorded_global_loss": metrics[-1]["global_loss"],
                    "weights": summary["weights"],
                    "bias": summary["bias"],
                    "training_complete": summary["training_complete"],
                    "training_failed": summary["training_failed"],
                    "metrics_path": _relative(metrics_path),
                    "checkpoint_path": _relative(
                        run_dir / "checkpoints" / "latest.json"
                    ),
                }
                formal_records[label].append(record)
                metrics_series[label].append(
                    [row["global_loss"] for row in metrics]
                )

        configs_summary = {}
        for label in CONFIG_ORDER:
            configs_summary[label] = {
                "worker_count": counts[label],
                "worker_ids": _worker_ids(config, label),
                "runs": formal_records[label],
                "aggregate": _aggregate(
                    formal_records[label],
                    metrics_series[label],
                    config.training.num_rounds,
                ),
            }

        single = configs_summary["single_worker"]["aggregate"]
        two = configs_summary["two_workers"]["aggregate"]
        comparison = {
            "final_weights_abs_diff": abs(
                single["weights"]["mean"] - two["weights"]["mean"]
            ),
            "final_bias_abs_diff": abs(
                single["bias"]["mean"] - two["bias"]["mean"]
            ),
            "final_loss_abs_diff": abs(
                single["final_loss"]["mean"] - two["final_loss"]["mean"]
            ),
            "training_seconds": _time_compare(
                single["training_seconds"], two["training_seconds"]
            ),
            "end_to_end_seconds": _time_compare(
                single["end_to_end_seconds"], two["end_to_end_seconds"]
            ),
            "steady_state_seconds": _time_compare(
                single["steady_state_seconds"], two["steady_state_seconds"]
            ),
            "mean_round_seconds": _time_compare(
                single["mean_round_seconds"], two["mean_round_seconds"]
            ),
        }
        correctness = {
            "weights_match": comparison["final_weights_abs_diff"]
            <= CORRECTNESS_TOLERANCE,
            "bias_match": comparison["final_bias_abs_diff"]
            <= CORRECTNESS_TOLERANCE,
            "final_loss_match": comparison["final_loss_abs_diff"]
            <= CORRECTNESS_TOLERANCE,
            "all_runs_completed": all(
                record["training_complete"]
                and not record["training_failed"]
                and record["final_round"] == config.training.num_rounds
                for label in CONFIG_ORDER
                for record in formal_records[label]
            ),
            "tolerance": CORRECTNESS_TOLERANCE,
        }
        correctness["all_passed"] = all(
            correctness[name]
            for name in (
                "weights_match",
                "bias_match",
                "final_loss_match",
                "all_runs_completed",
            )
        )

        summary = {
            "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "environment": {
                "python": platform.python_version(),
                "platform": platform.platform(),
                "processor": platform.processor() or "unknown",
                "cpu_count": os.cpu_count(),
            },
            "experiment": {
                "runs_per_config": args.runs,
                "warmup_runs": args.warmup_runs,
                "base_config_path": _relative(base_path),
                "base_config_sha256": hashlib.sha256(
                    base_path.read_bytes()
                ).hexdigest(),
                "worker_configs": {
                    label: _worker_ids(config, label) for label in CONFIG_ORDER
                },
                "dataset": asdict(config.dataset),
                "model": asdict(config.model),
                "training": asdict(config.training),
                "timing_definitions": TIMING_DEFINITIONS,
                "output_dir": _relative(output_dir),
            },
            "configs": configs_summary,
            "comparison": comparison,
            "correctness": correctness,
        }

        summary_path = output_dir / "summary.json"
        csv_path = output_dir / "summary.csv"
        stable_summary = PROJECT_ROOT / "results" / "benchmark_summary.json"
        stable_csv = PROJECT_ROOT / "results" / "benchmark_summary.csv"
        summary_path.write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        stable_summary.write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        _write_csv(csv_path, summary)
        _write_csv(stable_csv, summary)

        figure_dirs = [output_dir / "figures", PROJECT_ROOT / "results" / "figures"]
        figure_paths = create_figures(summary, figure_dirs)
        summary["figures"] = [_relative(path) for path in figure_paths]
        summary_path.write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        stable_summary.write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
        )

        for label in CONFIG_ORDER:
            aggregate = configs_summary[label]["aggregate"]
            LOGGER.info(
                "%s: training %.3fs ± %.3fs, end-to-end %.3fs ± %.3fs, "
                "final loss %.8f ± %.8f",
                label,
                aggregate["training_seconds"]["mean"],
                aggregate["training_seconds"]["std"],
                aggregate["end_to_end_seconds"]["mean"],
                aggregate["end_to_end_seconds"]["std"],
                aggregate["final_loss"]["mean"],
                aggregate["final_loss"]["std"],
            )
        if not correctness["all_passed"]:
            LOGGER.error("correctness checks failed: %s", correctness)
            return 1

        print("BENCHMARK_SUMMARY " + json.dumps(
            {
                "output_dir": _relative(output_dir),
                "summary": _relative(summary_path),
                "csv": _relative(csv_path),
                "figures": summary["figures"],
                "correctness": correctness,
            },
            ensure_ascii=False,
        ))
        return 0
    except (BenchmarkError, OSError, subprocess.TimeoutExpired) as exc:
        LOGGER.error("benchmark failed: %s", exc)
        return 1
    except Exception as exc:  # noqa: BLE001
        LOGGER.exception("unexpected benchmark failure: %s", exc)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
