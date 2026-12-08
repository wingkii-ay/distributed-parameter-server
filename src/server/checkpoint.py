"""Atomic JSON model checkpoints (PROJECT_SPEC.md section 6, 16.4/16.5).

The checkpoint contains the parameters *and* the round id they belong to.
Writes go to a temporary file in the same directory, are flushed and fsynced,
and only then replace ``latest.json`` atomically. A corrupt or incomplete
snapshot is never silently accepted: loading raises :class:`CheckpointError`
and the server refuses to start.
"""

from __future__ import annotations

import json
import logging
import math
import os
import tempfile
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from src.common.config import CheckpointSettings

LOGGER = logging.getLogger(__name__)
_REPLACE_ATTEMPTS = 5
_REPLACE_BACKOFF_SECONDS = 0.05


class CheckpointError(RuntimeError):
    """Raised when a checkpoint cannot be read, validated or written."""


def _is_transient_lock(exc: OSError) -> bool:
    """Windows antivirus/indexers briefly lock a just-written latest.json."""
    return isinstance(exc, PermissionError) or getattr(exc, "winerror", None) in (
        5,
        32,
    )


def _replace_with_retry(source: Path, destination: Path) -> None:
    last_error: OSError | None = None
    for attempt in range(1, _REPLACE_ATTEMPTS + 1):
        try:
            os.replace(source, destination)
            return
        except OSError as exc:
            if not _is_transient_lock(exc):
                raise
            last_error = exc
            if attempt >= _REPLACE_ATTEMPTS:
                break
            LOGGER.warning(
                "atomic replace hit a transient file lock (%s); retry %d/%d",
                exc,
                attempt,
                _REPLACE_ATTEMPTS - 1,
            )
            time.sleep(_REPLACE_BACKOFF_SECONDS * attempt)
    assert last_error is not None
    raise last_error


@dataclass(frozen=True)
class CheckpointSnapshot:
    round_id: int
    weights: float
    bias: float
    learning_rate: float
    timestamp: datetime


class CheckpointManager:
    def __init__(self, settings: CheckpointSettings) -> None:
        self._directory = settings.directory
        self._file_name = settings.file_name
        self._path = settings.directory / settings.file_name

    @property
    def path(self) -> Path:
        return self._path

    @property
    def directory(self) -> Path:
        return self._directory

    # ------------------------------------------------------------------ load

    def load(self) -> CheckpointSnapshot | None:
        """Return the stored snapshot, ``None`` if absent, or raise on corruption."""
        if not self._path.exists():
            return None
        try:
            text = self._path.read_text(encoding="utf-8")
        except OSError as exc:
            raise CheckpointError(
                f"cannot read checkpoint {self._path}: {exc}"
            ) from exc
        try:
            payload = json.loads(text)
        except json.JSONDecodeError as exc:
            raise self._invalid(f"invalid JSON ({exc})") from exc
        return self._parse(payload)

    def _invalid(self, reason: str) -> CheckpointError:
        return CheckpointError(f"invalid checkpoint {self._path}: {reason}")

    def _parse(self, payload: object) -> CheckpointSnapshot:
        if not isinstance(payload, dict):
            raise self._invalid("root must be a JSON object")

        round_id = payload.get("round_id")
        if (
            isinstance(round_id, bool)
            or not isinstance(round_id, int)
            or round_id < 0
        ):
            raise self._invalid("round_id must be a non-negative integer")

        weights = self._number(payload, "weights")
        bias = self._number(payload, "bias")
        learning_rate = self._number(payload, "learning_rate", positive=True)

        timestamp_raw = payload.get("timestamp")
        if not isinstance(timestamp_raw, str) or not timestamp_raw.strip():
            raise self._invalid("timestamp must be a non-empty ISO-8601 string")
        try:
            timestamp = datetime.fromisoformat(timestamp_raw)
        except ValueError as exc:
            raise self._invalid(f"timestamp is not ISO-8601 ({exc})") from exc

        return CheckpointSnapshot(
            round_id=round_id,
            weights=weights,
            bias=bias,
            learning_rate=learning_rate,
            timestamp=timestamp,
        )

    def _number(
        self, payload: dict[str, object], key: str, *, positive: bool = False
    ) -> float:
        value = payload.get(key)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise self._invalid(f"{key} must be a number")
        result = float(value)
        if not math.isfinite(result):
            raise self._invalid(f"{key} must be finite")
        if positive and result <= 0:
            raise self._invalid(f"{key} must be > 0")
        return result

    # ------------------------------------------------------------------ save

    def save(
        self,
        *,
        round_id: int,
        weights: float,
        bias: float,
        learning_rate: float,
        timestamp: datetime | None = None,
    ) -> CheckpointSnapshot:
        """Atomically persist a snapshot (temp file + fsync + os.replace)."""
        snapshot = self._validated_snapshot(
            round_id, weights, bias, learning_rate, timestamp
        )
        payload = {
            "round_id": snapshot.round_id,
            "weights": snapshot.weights,
            "bias": snapshot.bias,
            "learning_rate": snapshot.learning_rate,
            "timestamp": snapshot.timestamp.isoformat(timespec="seconds"),
        }

        self._directory.mkdir(parents=True, exist_ok=True)
        temp_path: Path | None = None
        try:
            fd, raw_temp_path = tempfile.mkstemp(
                dir=self._directory,
                prefix=f".{self._file_name}.",
                suffix=".tmp",
            )
            temp_path = Path(raw_temp_path)
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(payload, handle, ensure_ascii=False, indent=2)
                handle.write("\n")
                handle.flush()
                os.fsync(handle.fileno())
            _replace_with_retry(temp_path, self._path)
        except OSError as exc:
            raise CheckpointError(
                f"failed to write checkpoint {self._path}: {exc}"
            ) from exc
        finally:
            # A failed write must never leave temp files that look like a
            # snapshot; latest.json itself is only touched by os.replace.
            if temp_path is not None and temp_path.exists():
                try:
                    temp_path.unlink()
                except OSError:
                    pass
        return snapshot

    def _validated_snapshot(
        self,
        round_id: int,
        weights: float,
        bias: float,
        learning_rate: float,
        timestamp: datetime | None,
    ) -> CheckpointSnapshot:
        if isinstance(round_id, bool) or not isinstance(round_id, int) or round_id < 0:
            raise CheckpointError("round_id must be a non-negative integer")
        values = {"weights": weights, "bias": bias, "learning_rate": learning_rate}
        checked: dict[str, float] = {}
        for name, value in values.items():
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise CheckpointError(f"{name} must be a number")
            number = float(value)
            if not math.isfinite(number):
                raise CheckpointError(f"{name} must be finite")
            checked[name] = number
        if checked["learning_rate"] <= 0:
            raise CheckpointError("learning_rate must be > 0")
        moment = timestamp if timestamp is not None else datetime.now(timezone.utc)
        if not isinstance(moment, datetime):
            raise CheckpointError("timestamp must be a datetime")

        return CheckpointSnapshot(
            round_id=round_id,
            weights=checked["weights"],
            bias=checked["bias"],
            learning_rate=checked["learning_rate"],
            timestamp=moment,
        )
