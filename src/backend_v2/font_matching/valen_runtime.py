"""Own one offline Valen process using the Saber runtime."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import contextmanager, suppress
from functools import lru_cache
import json
import os
from pathlib import Path
import queue
import subprocess
from tempfile import TemporaryDirectory
import threading

from src.backend_v2.font_matching.config import VALEN_IDS
from src.backend_v2.font_matching.decisions import Decision, DecisionError, decode_response
from src.backend_v2.local_runtime import application_command, owned_process
from src.shared.model_catalog import MODELS_BY_ID, ModelFile, file_matches, installed_root, models_root
from src.storage_migrator.control import DataRootAlreadyLocked, DataRootLock, reject_links


@lru_cache(maxsize=48)
def _verified_file(path: Path, file: ModelFile, _file_state: tuple[int, ...]) -> bool:
    return file_matches(path, file)


class ValenDecisions:
    provider = "valen"
    batch_size = 1

    def __init__(self, model: str, check: Callable[[], None], *, scratch: Path) -> None:
        self.model = model
        self.check = check
        self.root = models_root()
        self.scratch = scratch

    @contextmanager
    def open(self):
        model_id = VALEN_IDS[self.model]
        model = MODELS_BY_ID[model_id]
        source = installed_root(model_id)
        # Verify imported checkpoints as well as installer downloads before
        # Transformers is allowed to execute their pinned Python code.
        for file in model.files:
            self.check()
            path = source / file.path
            reject_links(path.parent)
            reject_links(path)
            if not path.is_file():
                raise DecisionError("Valen 目录不完整或版本不符，请在模型管理中校验或修复")
            stat = path.stat()
            state = (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
            if not _verified_file(path, file, state):
                raise DecisionError("Valen 目录不完整或版本不符，请在模型管理中校验或修复")
        lock = DataRootLock(self.root / ".valen-inference")
        try:
            lock.acquire()
        except DataRootAlreadyLocked:
            raise DecisionError("另一个 Saber 实例正在使用 Valen，请稍后重试") from None
        weight_bytes = sum(file.size for file in model.files if file.path.endswith(".safetensors"))
        # Do not forward public broker credentials, provider keys or PYTHONPATH.
        allowed = {
            "systemroot", "windir", "path", "temp", "tmp", "home", "userprofile",
            "ld_library_path", "dyld_library_path", "cuda_visible_devices", "saber_valen_device",
            "systemdrive", "appdata", "localappdata", "programdata", "programfiles", "programfiles(x86)",
            "commonprogramfiles", "commonprogramfiles(x86)", "processor_architecture", "number_of_processors",
            "comspec", "pathext", "homedrive", "homepath",
            "user", "username", "logname", "lname",
        }
        env = {k: v for k, v in os.environ.items() if k.lower() in allowed}
        try:
            with TemporaryDirectory(prefix="valen-views-", dir=self.scratch) as temporary:
                self.images = Path(temporary)
                env.update(HF_HOME=str(self.images), HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                           HF_HUB_DISABLE_TELEMETRY="1", TOKENIZERS_PARALLELISM="false",
                           OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="4", MKL_NUM_THREADS="4")
                with owned_process(
                    [*application_command(), "--role", "valen", "--valen-model-dir", str(source / model.directory),
                     "--valen-weight-bytes", str(weight_bytes)],
                    cwd=self.root, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                    stderr=subprocess.DEVNULL, text=True, encoding="utf-8",
                ) as process:
                    self.process = process
                    self.replies = queue.Queue()
                    reader = threading.Thread(target=self._read_replies, daemon=True)
                    reader.start()
                    try:
                        ready = self._reply()
                        self.cache_identity = (model.revision, "valen-native-single-v1", ready["transformers"],
                                               ready["device"], ready["precision"], ready["torch"])
                        yield self
                    finally:
                        if process.stdin:
                            with suppress(BrokenPipeError):
                                process.stdin.close()
                        with suppress(subprocess.TimeoutExpired):
                            process.wait(timeout=1)
        finally:
            lock.release()

    def _read_replies(self) -> None:
        with self.process.stdout as stream:
            for line in stream:
                self.replies.put(line)
        self.replies.put(None)

    def _reply(self) -> dict:
        while True:
            self.check()
            try:
                raw = self.replies.get(timeout=0.5)
            except queue.Empty:
                continue
            if raw is None:
                raise DecisionError("Valen 推理进程退出，请检查设备内存和 Saber 运行日志")
            try:
                reply = json.loads(raw)
            except ValueError:
                raise DecisionError("Valen 运行环境返回了无效结果") from None
            if "error" in reply:
                raise DecisionError(reply["error"])
            return reply

    def score(self, views, questions, context, check) -> Decision:
        answers, usage = {}, {}
        base = [{"type": "text", "text": context}]

        def media(index: int, image: bytes) -> dict:
            path = self.images / f"{index}.png"
            path.write_bytes(image)
            return {"type": "image_url", "image_url": {"url": str(path)}}

        base.extend(media(index, image) for index, image in enumerate(views))
        for question in questions:
            check()
            state = base + ([media(len(views), question.image)] if question.image else [])
            request = {
                "state": {"messages": [{"role": "user", "content": state}]},
                "questions": {
                    question.name: {"type": "score", "instructions": question.instruction, "criteria": question.levels},
                },
            }
            try:
                self.process.stdin.write(json.dumps(request, ensure_ascii=True) + "\n")
                self.process.stdin.flush()
            except OSError:
                raise DecisionError("Valen 推理进程连接中断") from None
            result = decode_response(self._reply(), self.provider, self.model)
            answers.update(result.answers)
            for key, value in result.usage.items():
                if type(value) is int:
                    usage[key] = usage.get(key, 0) + value
        return Decision(self.model, answers, usage)
