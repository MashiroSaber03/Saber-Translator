"""Python and process ownership for local model runtimes."""

from contextlib import contextmanager, suppress
import ctypes
from functools import lru_cache
import os
import shutil
import signal
import subprocess
import sys

from src.backend_v2.launcher.windows_job import ChildProcessJob
from src.backend_v2.paths import project_root


@lru_cache(maxsize=1)
def torch_build() -> str:
    if sys.platform == "darwin":
        return "native"
    try:
        driver = ctypes.WinDLL("nvcuda.dll") if os.name == "nt" else ctypes.CDLL("libcuda.so.1")
        count, version = ctypes.c_int(), ctypes.c_int()
        if (driver.cuInit(0) != 0 or driver.cuDeviceGetCount(ctypes.byref(count)) != 0
                or count.value < 1 or driver.cuDriverGetVersion(ctypes.byref(version)) != 0):
            return "cpu"
        for minimum, build in ((13000, "cu130"), (12080, "cu128"), (12060, "cu126")):
            if version.value >= minimum:
                return build
    except (OSError, AttributeError):
        pass
    return "cpu"


def setup_python(runtime_name: str) -> list[str]:
    if not getattr(sys, "frozen", False):
        return [sys.executable]
    windows = os.name == "nt"
    candidates = [("py", ("-3.12",)), ("python3.12", ()), ("python", ())] if windows else [("python3.12", ())]
    for name, args in candidates:
        python = shutil.which(name)
        if not python:
            continue
        command = [python, *args]
        with suppress(OSError, subprocess.SubprocessError):
            version = subprocess.check_output(
                [*command, "-I", "--version"], timeout=5,
                stdin=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                creationflags=subprocess.CREATE_NO_WINDOW if windows else 0,
            )
            if version.startswith(b"Python 3.12."):
                return command
    raise RuntimeError(f"准备 {runtime_name} 环境需要系统安装 Python 3.12")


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
