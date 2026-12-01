"""Saber executable selection and process ownership for local models."""

from contextlib import contextmanager, suppress
import os
import signal
import subprocess
import sys

from src.backend_v2.launcher.windows_job import ChildProcessJob
from src.backend_v2.paths import project_root


def application_command() -> list[str]:
    if getattr(sys, "frozen", False):
        return [sys.executable]
    return [sys.executable, str(project_root() / "saber_v2.py")]


@contextmanager
def owned_process(cmd: list[str], **kwargs):
    with ChildProcessJob() as job:
        process = subprocess.Popen(
            cmd, **kwargs,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
            start_new_session=os.name != "nt",
        )
        assigned = False
        try:
            job.assign(process)
            assigned = True
            yield process
        finally:
            if process.poll() is None:
                if os.name == "nt":
                    if assigned:
                        job.close()
                    else:
                        process.kill()
                else:
                    with suppress(ProcessLookupError):
                        os.killpg(process.pid, signal.SIGKILL)
            process.wait()
