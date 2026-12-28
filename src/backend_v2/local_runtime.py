"""Saber executable selection and process ownership for local models."""

from contextlib import contextmanager, suppress
import os
import signal
import subprocess
import sys
from time import perf_counter

from src.backend_v2.launcher.windows_job import ChildProcessJob
from src.backend_v2.paths import project_root


def application_command() -> list[str]:
    if getattr(sys, "frozen", False):
        return [sys.executable]
    return [sys.executable, str(project_root() / "saber_v2.py")]


@contextmanager
def owned_process(cmd: list[str], *, spawn_timings: dict | None = None, **kwargs):
    started = perf_counter()
    with ChildProcessJob() as job:
        prepared = perf_counter()
        # A cancelled launch may leave all three pipes unused. Popen closes
        # them and reaps the child after the ownership cleanup below.
        with subprocess.Popen(
            cmd, **kwargs,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
            start_new_session=os.name != "nt",
        ) as process:
            launched = perf_counter()
            assigned = False
            try:
                job.assign(process)
                assigned = True
                if spawn_timings is not None:
                    ready = perf_counter()
                    spawn_timings.update(
                        pid=process.pid,
                        spawn_ms=round((ready - started) * 1000),
                        job_setup_ms=round((prepared - started) * 1000),
                        popen_ms=round((launched - prepared) * 1000),
                        job_assign_ms=round((ready - launched) * 1000),
                    )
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
