"""Report readiness of the container's existing API, storage and Worker."""

import json
from pathlib import Path
from urllib.request import urlopen

import psutil

from src.backend_v2.paths import data_root_fingerprint
from src.storage_migrator.control import business_ready
from src.version import STORAGE_VERSION


def main() -> int:
    root = Path("/var/lib/saber/data-v2")
    if not business_ready(root):
        return 1
    try:
        with urlopen("http://127.0.0.1:5000/api/v2/health", timeout=3) as response:
            api = json.load(response)
        worker = json.loads((root / "runtime" / "worker-ready.json").read_text("utf-8"))
        process = psutil.Process(worker["pid"])
        ready = (
            api["status"] == "ok"
            and worker["storageVersion"] == STORAGE_VERSION
            and worker["dataRootFingerprint"] == data_root_fingerprint(root)
            and process.status() != psutil.STATUS_ZOMBIE
            and any(argument == "worker" for argument in process.cmdline())
        )
    except (OSError, ValueError, KeyError, psutil.Error):
        return 1
    return 0 if ready else 1


if __name__ == "__main__":
    raise SystemExit(main())
