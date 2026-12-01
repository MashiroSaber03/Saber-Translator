"""Run FLUX.3 in a child process using Saber's runtime."""

from collections.abc import Callable
import json
import logging
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from threading import Lock

from PIL import Image

from src.backend_v2.local_runtime import application_command, owned_process
from src.shared.memory_errors import is_memory_allocation_error
from src.shared.model_catalog import require_local_models
from src.shared.user_logging import user_log

LOGGER = logging.getLogger(__name__)
_inference_lock = Lock()


def _wait_for_inference(
    process: subprocess.Popen[bytes], check_active: Callable[[], None] | None,
) -> int:
    if check_active is None:
        return process.wait()
    while True:
        check_active()
        try:
            exit_code = process.wait(timeout=0.25)
        except subprocess.TimeoutExpired:
            continue
        check_active()
        return exit_code


def generate_flux3_background(
    image: Image.Image, *, check_active: Callable[[], None] | None = None,
) -> Image.Image:
    require_local_models(("flux3",))
    with _inference_lock, TemporaryDirectory(prefix="saber-flux3-") as temporary:
        directory = Path(temporary)
        with image.convert("RGB") as rgb:
            rgb.save(directory / "source.png")
        if check_active is not None:
            check_active()
        with (directory / "comfy.log").open("w+b") as output, owned_process(
            [*application_command(), "--role", "flux3", "--flux3-work-dir", temporary],
            stdin=subprocess.DEVNULL, stdout=output, stderr=subprocess.STDOUT,
        ) as process:
            exit_code = _wait_for_inference(process, check_active)
            if exit_code:
                output.seek(0, 2)
                output.seek(max(0, output.tell() - 4096))
                detail = output.read().decode("utf-8", "replace")
                LOGGER.error("FLUX.3 inference exited with status %s: %s", exit_code, detail)
                if is_memory_allocation_error(RuntimeError(detail)):
                    raise RuntimeError("FLUX.3 可用内存或显存不足，请释放资源后重试") from None
                raise RuntimeError("FLUX.3 推理失败，请检查模型管理中的安装状态及 Worker 日志")
        stats = json.loads((directory / "metrics.json").read_text("utf-8"))
        memory = ""
        if "allocatedMiB" in stats:
            memory = f"｜CUDA 峰值 {stats['allocatedMiB']} MiB 已分配 / {stats['reservedMiB']} MiB 已保留"
        user_log("system", (
            f"FLUX.3 原生模型｜flow_map={stats['flow_map']}｜{stats['device']}｜"
            f"推理 {stats['width']}×{stats['height']}｜初始化 {stats['initializationSeconds']} 秒｜"
            f"提示词{'复用' if stats['promptCached'] else '编码'} ({stats['encoder']}) {stats['conditioningSeconds']} 秒｜"
            f"{stats['samplingSteps']} 步采样 {stats['samplingSeconds']} 秒 / 推理 {stats['seconds']} 秒{memory}"
        ))
        with Image.open(directory / "result.png") as generated:
            return generated.convert("RGB")
