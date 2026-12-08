"""Logging setup shared by the server and worker processes."""

from __future__ import annotations

import logging
import sys
from pathlib import Path

_LOG_FORMAT = "%(asctime)s %(levelname)-8s [%(name)s] %(message)s"
_configured = False


def setup_logging(
    level: str, log_dir: Path | None = None, file_name: str | None = None
) -> logging.Logger:
    """Configure the root logger with console output and an optional file.

    Each process writes its own log file so that concurrent server/worker
    processes never contend for the same file.
    """
    global _configured
    root = logging.getLogger()
    if _configured:
        return root

    root.setLevel(level.upper())
    formatter = logging.Formatter(_LOG_FORMAT)

    console = logging.StreamHandler(sys.stdout)
    console.setFormatter(formatter)
    root.addHandler(console)

    if log_dir is not None and file_name:
        log_dir.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_dir / file_name, encoding="utf-8")
        file_handler.setFormatter(formatter)
        root.addHandler(file_handler)

    _configured = True
    return root


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(name)
