"""Shared pytest fixtures: an in-process Parameter Server on an ephemeral port."""

from __future__ import annotations

import sys
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.common.config import AppConfig, load_config
from src.server.parameter_server import RunningServer, create_server


@pytest.fixture(scope="session")
def config() -> AppConfig:
    """The real project configuration, isolated for tests.

    The server binds an ephemeral port; checkpointing and metrics collection are
    disabled so tests never read or write the developer's ``checkpoints/`` or
    ``results/`` directories. Dedicated tests enable them with ``tmp_path``.
    """
    loaded = load_config(PROJECT_ROOT / "config" / "config.json")
    return replace(
        loaded,
        server=replace(loaded.server, port=0),
        checkpoint=replace(loaded.checkpoint, enabled=False),
        metrics=replace(loaded.metrics, enabled=False),
    )


@pytest.fixture(scope="module")
def running_server(config: AppConfig) -> Iterator[RunningServer]:
    server = create_server(config)
    yield server
    server.stop(grace=0.0)
