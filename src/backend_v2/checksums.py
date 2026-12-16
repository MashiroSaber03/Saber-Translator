"""Streaming checksums shared by backend-owned file workflows."""

from __future__ import annotations

import hashlib
from collections.abc import Callable
from pathlib import Path


def sha256_file(path: Path, *, check: Callable[[], None] | None = None) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while chunk := source.read(1024 * 1024):
            digest.update(chunk)
            if check and source.tell() % (32 * 1024 * 1024) == 0:
                check()
    return digest.hexdigest()
