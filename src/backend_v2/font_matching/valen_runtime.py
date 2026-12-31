"""Own one offline Valen process using the Saber runtime."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import ExitStack, contextmanager, suppress
import json
import os
from pathlib import Path
import queue
import subprocess
from tempfile import TemporaryDirectory
import threading
import time

from src.backend_v2.checksums import sha256_file
from src.backend_v2.font_matching.config import VALEN_IDS, valen_protocol, valen_supports_shared_state
from src.backend_v2.font_matching.decisions import Decision, DecisionError, decode_response
from src.backend_v2.local_runtime import application_command, owned_process
from src.shared.model_catalog import MODELS_BY_ID, installed_root, models_root
from src.storage_migrator.control import DataRootAlreadyLocked, DataRootLock, reject_links


class ValenSession:
    """Keep a single worker-owned model hot between adjacent requests, never its images."""

    def __init__(self):
        self._stack = ExitStack()
        self.verified: dict[Path, tuple] = {}
        self._active: ValenDecisions | None = None
        self._lock = threading.Lock()

    def release(self):
        if self._active is None:
            return
        with self._lock:
            self._active = None
            self._stack.close()

    @contextmanager
    def use(self, requested: ValenDecisions):
        with self._lock:
            live = self._active
            self._active = None
            if (not live or live.model != requested.model or live.scratch != requested.scratch
                    or live.process.poll() is not None):
                self._stack.close()
                live = self._stack.enter_context(requested.spawn())
            live.check = requested.check
            try:
                yield live
                for file in live.images.glob("*.png"):
                    file.unlink()
            except BaseException:
                self._stack.close()
                raise
            live.check = lambda: None
            self._active = live


class ValenDecisions:
    provider = "valen"
    batch_size = 1
    protocol = "valen-native-single-v1"

    def __init__(self, model: str, check: Callable[[], None], *, scratch: Path,
                 session: ValenSession | None = None) -> None:
        self.model = model
        self.protocol = valen_protocol(model)
        self.single_question = not valen_supports_shared_state(model)
        self.check = check
        self.root = models_root()
        self.scratch = scratch
        self.session = session

    def open(self):
        return self.session.use(self) if self.session else self.spawn()

    @contextmanager
    def spawn(self):
        model_id = VALEN_IDS[self.model]
        model = MODELS_BY_ID[model_id]
        source = installed_root(model_id)
        verified = self.session.verified if self.session else {}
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
            state = (file.sha256, stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
            if verified.get(path) == state:
                continue
            if stat.st_size != file.size or sha256_file(path, check=self.check) != file.sha256:
                raise DecisionError("Valen 目录不完整或版本不符，请在模型管理中校验或修复")
            verified[path] = state
        lock = DataRootLock(self.root / ".valen-inference")
        try:
            lock.acquire()
        except DataRootAlreadyLocked:
            raise DecisionError("另一个 Saber 实例正在使用 Valen，请稍后重试") from None
        weight_bytes = sum(file.size for file in model.files if file.path.endswith((".safetensors", ".gguf")))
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
                        self.cache_identity = (model.revision, self.protocol, ready["transformers"],
                                               ready["device"], ready["precision"], ready["torch"])
                        yield self
                    finally:
                        if process.stdin:
                            with suppress(BrokenPipeError):
                                process.stdin.close()
        finally:
            lock.release()

    def _read_replies(self) -> None:
        with self.process.stdout as stream:
            for line in stream:
                self.replies.put(line)
        self.replies.put(None)

    def _reply(self) -> dict:
        deadline = time.monotonic() + 300
        while True:
            self.check()
            if time.monotonic() > deadline:
                raise DecisionError("等待 Valen 本地推理超时，请检查设备资源后重试")
            try:
                raw = self.replies.get(timeout=0.25)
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
        # Legacy Valen runs one question per forward pass; Valen 1.5 batches
        # image-free attribute questions over shared state while keeping
        # candidate specimen comparisons isolated.
        if self.single_question and len(questions) != 1:
            raise DecisionError(f"{self.model} 每次只能处理一个评分问题")
        candidate_images = [q.image for q in questions if q.image is not None]
        if candidate_images and len(questions) != 1:
            raise DecisionError("Valen 每次只能比较一款候选字体")
        check()
        content = [{"type": "text", "text": context}]
        for index, image in enumerate((*views, *candidate_images)):
            path = self.images / f"{index}.png"
            path.write_bytes(image)
            content.append({"type": "image_url", "image_url": {"url": str(path)}})
        request = {
            "state": {"messages": [{"role": "user", "content": content}]},
            "questions": {
                question.name: {"type": "score", "instructions": question.instruction, "criteria": question.levels}
                for question in questions
            },
        }
        try:
            self.process.stdin.write(json.dumps(request, ensure_ascii=True) + "\n")
            self.process.stdin.flush()
        except OSError:
            raise DecisionError("Valen 推理进程连接中断") from None
        return decode_response(self._reply(), self.provider, self.model)
