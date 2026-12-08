#!/usr/bin/env python
"""Start the Parameter Server process."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.common.config import DEFAULT_CONFIG_PATH, ConfigError, load_config
from src.common.logger import setup_logging
from src.server.checkpoint import CheckpointError
from src.server.parameter_server import serve

LOGGER = logging.getLogger(__name__)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Start the Parameter Server.")
    parser.add_argument(
        "--config", default=str(DEFAULT_CONFIG_PATH), help="path to config.json"
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        config = load_config(args.config)
    except ConfigError as exc:
        print(f"configuration error: {exc}", file=sys.stderr)
        return 2

    setup_logging(config.logging.level, config.logging.directory, "server.log")
    try:
        serve(config)
    except CheckpointError as exc:
        LOGGER.error("cannot start Parameter Server: %s", exc)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
