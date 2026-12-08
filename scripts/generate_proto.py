#!/usr/bin/env python
"""Regenerate the gRPC Python sources from proto/parameter_server.proto.

The generated *_pb2_grpc.py imports its sibling module absolutely; inside the
``src.generated`` package it must be a relative import. This script performs
that rewrite so ``from src.generated import ...`` works everywhere.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROTO_DIR = PROJECT_ROOT / "proto"
OUTPUT_DIR = PROJECT_ROOT / "src" / "generated"
PROTO_FILE = PROTO_DIR / "parameter_server.proto"
GRPC_STUB = OUTPUT_DIR / "parameter_server_pb2_grpc.py"

ABSOLUTE_IMPORT = "import parameter_server_pb2 as"
RELATIVE_IMPORT = "from . import parameter_server_pb2 as"


def main() -> int:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    command = [
        sys.executable,
        "-m",
        "grpc_tools.protoc",
        f"-I{PROTO_DIR}",
        f"--python_out={OUTPUT_DIR}",
        f"--grpc_python_out={OUTPUT_DIR}",
        str(PROTO_FILE),
    ]
    print("running:", " ".join(command))
    subprocess.run(command, check=True, cwd=str(PROJECT_ROOT))

    text = GRPC_STUB.read_text(encoding="utf-8")
    if ABSOLUTE_IMPORT in text:
        GRPC_STUB.write_text(
            text.replace(ABSOLUTE_IMPORT, RELATIVE_IMPORT), encoding="utf-8"
        )
        print(f"rewrote import in {GRPC_STUB.name} to a package-relative import")
    elif RELATIVE_IMPORT not in text:
        print(
            f"error: expected import not found in {GRPC_STUB.name}; "
            "grpc_tools output format changed",
            file=sys.stderr,
        )
        return 1

    print("generated sources in", OUTPUT_DIR)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
