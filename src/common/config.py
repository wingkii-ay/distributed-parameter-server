"""Load and validate the project configuration.

Every tunable value lives in ``config/config.json``; modules must not hardcode
training or communication parameters (PROJECT_SPEC.md section 7.3).
"""

from __future__ import annotations

import json
import logging
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "config.json"


class ConfigError(ValueError):
    """Raised when the configuration file is missing, malformed or invalid."""


@dataclass(frozen=True)
class ServerSettings:
    host: str
    port: int
    max_workers: int

    @property
    def address(self) -> str:
        return f"{self.host}:{self.port}"


@dataclass(frozen=True)
class WorkerSettings:
    ids: tuple[str, ...]
    startup_timeout_seconds: float
    connect_retry_interval_seconds: float


@dataclass(frozen=True)
class RpcSettings:
    timeout_seconds: float
    # Client-side SubmitGradient deadline = barrier timeout + this grace, so the
    # server can report a barrier timeout before the RPC deadline expires.
    submit_timeout_grace_seconds: float


@dataclass(frozen=True)
class BarrierSettings:
    timeout_seconds: float


@dataclass(frozen=True)
class ModelSettings:
    initial_weight: float
    initial_bias: float
    learning_rate: float


@dataclass(frozen=True)
class DatasetSettings:
    num_samples: int
    true_weight: float
    true_bias: float
    noise_std: float
    x_min: float
    x_max: float
    seed: int


@dataclass(frozen=True)
class TrainingSettings:
    num_rounds: int


@dataclass(frozen=True)
class CheckpointSettings:
    enabled: bool
    directory: Path
    file_name: str


@dataclass(frozen=True)
class MetricsSettings:
    enabled: bool
    directory: Path
    file_name: str


@dataclass(frozen=True)
class LoggingSettings:
    level: str
    directory: Path


@dataclass(frozen=True)
class AppConfig:
    server: ServerSettings
    workers: WorkerSettings
    rpc: RpcSettings
    barrier: BarrierSettings
    model: ModelSettings
    dataset: DatasetSettings
    training: TrainingSettings
    checkpoint: CheckpointSettings
    metrics: MetricsSettings
    logging: LoggingSettings
    source: Path


def _section(data: dict[str, Any], name: str) -> dict[str, Any]:
    value = data.get(name)
    if not isinstance(value, dict):
        raise ConfigError(f"missing or invalid section: {name!r}")
    return value


def _str(section: dict[str, Any], key: str, where: str) -> str:
    value = section.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(f"{where}.{key} must be a non-empty string")
    return value.strip()


def _bool(section: dict[str, Any], key: str, where: str) -> bool:
    value = section.get(key)
    if not isinstance(value, bool):
        raise ConfigError(f"{where}.{key} must be a boolean")
    return value


def _int(
    section: dict[str, Any],
    key: str,
    where: str,
    *,
    minimum: int | None = None,
    maximum: int | None = None,
) -> int:
    value = section.get(key)
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConfigError(f"{where}.{key} must be an integer")
    if minimum is not None and value < minimum:
        raise ConfigError(f"{where}.{key} must be >= {minimum}")
    if maximum is not None and value > maximum:
        raise ConfigError(f"{where}.{key} must be <= {maximum}")
    return value


def _float(
    section: dict[str, Any],
    key: str,
    where: str,
    *,
    positive: bool = False,
) -> float:
    value = section.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigError(f"{where}.{key} must be a number")
    result = float(value)
    if not math.isfinite(result):
        raise ConfigError(f"{where}.{key} must be finite")
    if positive and result <= 0:
        raise ConfigError(f"{where}.{key} must be > 0")
    return result


def _worker_ids(section: dict[str, Any], where: str) -> tuple[str, ...]:
    value = section.get("ids")
    if not isinstance(value, list) or not value:
        raise ConfigError(f"{where}.ids must be a non-empty list")
    ids: list[str] = []
    for item in value:
        if not isinstance(item, str) or not item.strip():
            raise ConfigError(f"{where}.ids must contain non-empty strings")
        ids.append(item.strip())
    duplicates = {item for item in ids if ids.count(item) > 1}
    if duplicates:
        raise ConfigError(f"{where}.ids contains duplicate entries: {sorted(duplicates)}")
    return tuple(ids)


def load_config(path: str | Path | None = None) -> AppConfig:
    """Load and validate the configuration file.

    Relative paths are resolved against the current working directory; the
    default logging directory is resolved against the project root.
    """
    config_path = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    if not config_path.is_absolute():
        config_path = (Path.cwd() / config_path).resolve()
    if not config_path.is_file():
        raise ConfigError(f"configuration file not found: {config_path}")

    try:
        data = json.loads(config_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ConfigError(f"invalid JSON in {config_path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ConfigError(f"configuration root must be a JSON object: {config_path}")

    server = _section(data, "server")
    workers = _section(data, "workers")
    rpc = _section(data, "rpc")
    barrier = _section(data, "barrier")
    model = _section(data, "model")
    dataset = _section(data, "dataset")
    training = _section(data, "training")
    checkpoint = _section(data, "checkpoint")
    metrics = _section(data, "metrics")
    log = _section(data, "logging")

    server_settings = ServerSettings(
        host=_str(server, "host", "server"),
        port=_int(server, "port", "server", minimum=0, maximum=65535),
        max_workers=_int(server, "max_workers", "server", minimum=1),
    )

    worker_settings = WorkerSettings(
        ids=_worker_ids(workers, "workers"),
        startup_timeout_seconds=_float(
            workers, "startup_timeout_seconds", "workers", positive=True
        ),
        connect_retry_interval_seconds=_float(
            workers, "connect_retry_interval_seconds", "workers", positive=True
        ),
    )

    rpc_settings = RpcSettings(
        timeout_seconds=_float(rpc, "timeout_seconds", "rpc", positive=True),
        submit_timeout_grace_seconds=_float(
            rpc, "submit_timeout_grace_seconds", "rpc", positive=True
        ),
    )
    barrier_settings = BarrierSettings(
        timeout_seconds=_float(barrier, "timeout_seconds", "barrier", positive=True)
    )
    model_settings = ModelSettings(
        initial_weight=_float(model, "initial_weight", "model"),
        initial_bias=_float(model, "initial_bias", "model"),
        learning_rate=_float(model, "learning_rate", "model", positive=True),
    )

    x_min = _float(dataset, "x_min", "dataset")
    x_max = _float(dataset, "x_max", "dataset")
    if x_min >= x_max:
        raise ConfigError("dataset.x_min must be smaller than dataset.x_max")
    noise_std = _float(dataset, "noise_std", "dataset")
    if noise_std < 0:
        raise ConfigError("dataset.noise_std must be >= 0")
    dataset_settings = DatasetSettings(
        num_samples=_int(dataset, "num_samples", "dataset", minimum=1),
        true_weight=_float(dataset, "true_weight", "dataset"),
        true_bias=_float(dataset, "true_bias", "dataset"),
        noise_std=noise_std,
        x_min=x_min,
        x_max=x_max,
        seed=_int(dataset, "seed", "dataset", minimum=0),
    )
    training_settings = TrainingSettings(
        num_rounds=_int(training, "num_rounds", "training", minimum=1)
    )

    checkpoint_dir = Path(_str(checkpoint, "dir", "checkpoint")).expanduser()
    if not checkpoint_dir.is_absolute():
        checkpoint_dir = (PROJECT_ROOT / checkpoint_dir).resolve()
    checkpoint_file = _str(checkpoint, "file_name", "checkpoint")
    if Path(checkpoint_file).name != checkpoint_file:
        raise ConfigError("checkpoint.file_name must be a plain file name")
    checkpoint_settings = CheckpointSettings(
        enabled=_bool(checkpoint, "enabled", "checkpoint"),
        directory=checkpoint_dir,
        file_name=checkpoint_file,
    )

    metrics_dir = Path(_str(metrics, "dir", "metrics")).expanduser()
    if not metrics_dir.is_absolute():
        metrics_dir = (PROJECT_ROOT / metrics_dir).resolve()
    metrics_file = _str(metrics, "file_name", "metrics")
    if Path(metrics_file).name != metrics_file:
        raise ConfigError("metrics.file_name must be a plain file name")
    metrics_settings = MetricsSettings(
        enabled=_bool(metrics, "enabled", "metrics"),
        directory=metrics_dir,
        file_name=metrics_file,
    )

    level = _str(log, "level", "logging").upper()
    if level not in logging.getLevelNamesMapping():
        raise ConfigError(f"logging.level is not a valid log level: {level!r}")
    log_dir = Path(_str(log, "dir", "logging")).expanduser()
    if not log_dir.is_absolute():
        log_dir = (PROJECT_ROOT / log_dir).resolve()

    return AppConfig(
        server=server_settings,
        workers=worker_settings,
        rpc=rpc_settings,
        barrier=barrier_settings,
        model=model_settings,
        dataset=dataset_settings,
        training=training_settings,
        checkpoint=checkpoint_settings,
        metrics=metrics_settings,
        logging=LoggingSettings(level=level, directory=log_dir),
        source=config_path,
    )
