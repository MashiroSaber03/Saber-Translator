"""Run one page through the isolated FLUX.3 model."""

import json
import logging
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from threading import Lock

from PIL import Image

from src.backend_v2.flux3_runtime import flux3_command
from src.backend_v2.local_runtime import owned_process
from src.shared.memory_errors import is_memory_allocation_error
from src.shared.model_catalog import installed_root, require_local_models
from src.shared.user_logging import user_log

LOGGER = logging.getLogger(__name__)
_inference_lock = Lock()


def generate_flux3_background(image: Image.Image) -> Image.Image:
    require_local_models(("flux3",))
    command = flux3_command(installed_root("flux3"))
    with _inference_lock, TemporaryDirectory(prefix="saber-flux3-") as temporary:
        directory = Path(temporary)
        source, result, metrics = (directory / name for name in ("source.png", "result.png", "metrics.json"))
        with image.convert("RGB") as rgb:
            rgb.save(source)
        with (directory / "comfy.log").open("w+b") as output, owned_process(
            [*command, str(source), str(result), str(metrics)],
            stdin=subprocess.DEVNULL, stdout=output, stderr=subprocess.STDOUT,
        ) as process:
            if process.wait():
                output.seek(0, 2)
                output.seek(max(0, output.tell() - 4096))
                detail = output.read().decode("utf-8", "replace")
                LOGGER.error("FLUX.3 inference failed: %s", detail)
                if is_memory_allocation_error(RuntimeError(detail)):
                    raise RuntimeError("FLUX.3 可用内存或显存不足，请释放资源后重试") from None
                raise RuntimeError("FLUX.3 推理失败，请检查模型管理中的安装状态及 Worker 日志")
        stats = json.loads(metrics.read_text("utf-8"))
        user_log("system", (
            f"FLUX.3 原生模型｜flow_map={stats['flow_map']}｜{stats['device']}｜"
            f"推理 {stats['width']}×{stats['height']}｜初始化 {stats['initializationSeconds']} 秒｜"
            f"提示词{'复用' if stats['promptCached'] else '编码'} ({stats['encoder']}) {stats['conditioningSeconds']} 秒｜"
            f"{stats['samplingSteps']} 步采样 {stats['samplingSeconds']} 秒 / 推理 {stats['seconds']} 秒｜"
            f"CUDA 峰值 {stats['allocatedMiB']} MiB 已分配 / "
            f"{stats['reservedMiB']} MiB 已保留"
        ))
        with Image.open(result) as generated:
            return generated.convert("RGB")
