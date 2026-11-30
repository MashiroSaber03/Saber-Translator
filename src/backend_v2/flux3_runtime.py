"""Install the pinned ComfyUI runtime only through model management."""

from collections.abc import Callable
import logging
from pathlib import Path
import subprocess
from tempfile import TemporaryFile
import zipfile

from src.backend_v2.local_runtime import owned_process, setup_python, torch_build
from src.shared.model_catalog import (
    FLUX3_MODEL,
    flux3_code_directories,
    flux3_python,
    flux3_runtime_directory,
    flux3_runtime_identity,
    flux3_runtime_ready,
)
from src.shared.path_helpers import resource_path
from src.storage_migrator.control import reject_links

LOGGER = logging.getLogger(__name__)


def require_flux3_cuda() -> str:
    build = torch_build()
    if not build.startswith("cu"):
        raise RuntimeError("FLUX.3 需要支持 CUDA 12.6 或更高版本的 NVIDIA 显卡驱动")
    return build


def flux3_command(root: Path) -> list[str]:
    return [
        str(flux3_python(root)), "-Iu",
        resource_path("src/interfaces/flux3_child.py"),
        *(str(path) for path in flux3_code_directories(root)),
        str(root / FLUX3_MODEL.directory),
    ]


def prepare_flux3_runtime(root: Path, check: Callable[[], None]) -> None:
    if flux3_runtime_ready(root):
        return
    build = require_flux3_cuda()
    installer = setup_python("FLUX.3")
    runtime = flux3_runtime_directory(root)
    python = flux3_python(root)
    reject_links(runtime)
    reject_links(python.parent.parent)
    runtime.mkdir(parents=True, exist_ok=True)
    for file in FLUX3_MODEL.files:
        if file.path.endswith(".zip"):
            check()
            with zipfile.ZipFile(root / file.path) as archive:
                archive.extractall(runtime)

    installer_pip = [str(python), "-Im", "pip", "install", "--timeout", "60", "--no-cache-dir", "--only-binary=:all:"]
    pip = [*installer_pip, "--resume-retries", "5"]
    steps = (
        ("创建 Python 环境", [*installer, "-Im", "venv", str(python.parent.parent)]),
        ("准备支持续传的 pip", [*installer_pip, "pip==25.3"]),
        ("安装 CUDA PyTorch", [
            *pip, "--index-url", f"https://download.pytorch.org/whl/{build}",
            f"torch==2.11.0+{build}", f"torchvision==0.26.0+{build}",
        ]),
        ("安装 ComfyUI 依赖", [
            *pip, "comfy-kitchen==0.2.37", "comfy-aimdo==0.5.6", "transformers==5.15.0",
            "gguf==0.19.0", "torchsde", "einops", "numpy", "sentencepiece", "safetensors",
            "aiohttp", "pyyaml", "pillow", "scipy", "tqdm", "psutil", "requests",
            "av>=17.0.0", "simpleeval>=1.0.0", "blake3", "pydantic",
        ]),
        ("验证 CUDA 和 ComfyUI", flux3_command(root)),
    )
    for label, command in steps:
        check()
        with TemporaryFile(mode="w+b") as output, owned_process(
            command, stdin=subprocess.DEVNULL, stdout=output, stderr=subprocess.STDOUT,
        ) as process:
            while True:
                check()
                try:
                    code = process.wait(timeout=0.5)
                    break
                except subprocess.TimeoutExpired:
                    pass
            if code:
                output.seek(0, 2)
                output.seek(max(0, output.tell() - 4096))
                LOGGER.error("FLUX.3 %s: %s", label, output.read().decode("utf-8", "replace"))
                raise RuntimeError(f"FLUX.3 {label}失败，请检查显卡驱动、Python 3.12、磁盘空间和下载网络")
    (runtime / ".ready").write_text(flux3_runtime_identity(), "ascii")
