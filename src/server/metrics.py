"""Structured per-round training metrics (JSONL).

One record is appended after each completed round:

    {"round_id": 1, "global_loss": ..., "weights": ..., "bias": ...,
     "elapsed_seconds": ..., "total_samples": 10000, "worker_count": 2}

``elapsed_seconds`` is measured by the Parameter Server with
``time.perf_counter()`` between consecutive round completions. The first round
therefore includes the wait for the first worker submissions (process start).

Each PS process owns its metrics file: the first write truncates the file, so
benchmark runs must point each run at a distinct path.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from src.common.config import MetricsSettings

_REQUIRED_NUMBERS = ("global_loss", "weights", "bias", "elapsed_seconds")


class MetricsError(RuntimeError):
    """Raised when a metrics file cannot be written or parsed."""


class MetricsWriter:
    def __init__(self, settings: MetricsSettings) -> None:
        self._directory = settings.directory
        self._path = settings.directory / settings.file_name
        self._started = False

    @property
    def path(self) -> Path:
        return self._path

    def write_round(
        self,
        *,
        round_id: int,
        global_loss: float,
        weights: float,
        bias: float,
        elapsed_seconds: float,
        total_samples: int,
        worker_count: int,
    ) -> dict[str, Any]:
        if isinstance(round_id, bool) or not isinstance(round_id, int) or round_id < 1:
            raise MetricsError("round_id must be a positive integer")
        record: dict[str, Any] = {
            "round_id": round_id,
            "global_loss": float(global_loss),
            "weights": float(weights),
            "bias": float(bias),
            "elapsed_seconds": float(elapsed_seconds),
            "total_samples": int(total_samples),
            "worker_count": int(worker_count),
        }
        for name in _REQUIRED_NUMBERS:
            value = record[name]
            if not math.isfinite(value):
                raise MetricsError(f"{name} must be finite, got {value!r}")
        if record["elapsed_seconds"] < 0:
            raise MetricsError("elapsed_seconds must be >= 0")
        if record["total_samples"] <= 0 or record["worker_count"] <= 0:
            raise MetricsError("total_samples and worker_count must be > 0")

        try:
            self._directory.mkdir(parents=True, exist_ok=True)
            mode = "a" if self._started else "w"
            with self._path.open(mode, encoding="utf-8") as handle:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            self._started = True
        except OSError as exc:
            raise MetricsError(
                f"failed to write metrics {self._path}: {exc}"
            ) from exc
        return record


def load_metrics(path: Path) -> list[dict[str, Any]]:
    """Read and validate a JSONL metrics file."""
    if not path.is_file():
        raise MetricsError(f"metrics file not found: {path}")
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise MetricsError(f"cannot read metrics {path}: {exc}") from exc

    records: list[dict[str, Any]] = []
    for line_number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            payload = json.loads(line)
        except json.JSONDecodeError as exc:
            raise MetricsError(
                f"invalid JSON at {path}:{line_number}: {exc}"
            ) from exc
        if not isinstance(payload, dict):
            raise MetricsError(f"record at {path}:{line_number} is not an object")

        round_id = payload.get("round_id")
        if (
            isinstance(round_id, bool)
            or not isinstance(round_id, int)
            or round_id < 1
        ):
            raise MetricsError(
                f"record at {path}:{line_number} has an invalid round_id"
            )
        for name in _REQUIRED_NUMBERS:
            value = payload.get(name)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(float(value))
            ):
                raise MetricsError(
                    f"record at {path}:{line_number} has an invalid {name}"
                )
        for name in ("total_samples", "worker_count"):
            value = payload.get(name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise MetricsError(
                    f"record at {path}:{line_number} has an invalid {name}"
                )
        if float(payload["elapsed_seconds"]) < 0:
            raise MetricsError(
                f"record at {path}:{line_number} has a negative elapsed_seconds"
            )
        records.append(payload)

    if not records:
        raise MetricsError(f"metrics file is empty: {path}")
    return records
