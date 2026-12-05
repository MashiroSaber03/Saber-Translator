"""Worker-owned local model unloading and its durable control channel."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from functools import cached_property
import gc
import logging
import sys
import time
from typing import Any
import uuid

from sqlalchemy import Engine, exists, select, update

from src.backend_v2.local_models import (
    LOCAL_MODEL_IDS,
    loaded_local_model_device,
    normalize_resident_models,
    release_loaded_local_model,
)
from src.backend_v2.scheduling_policy import (
    DEFAULT_SCHEDULING_POLICY,
    available_memory_mib,
)
from src.backend_v2.serialization import canonical_json as _json
from src.backend_v2.timestamps import utcnow
from src.backend_v2.storage.database import immediate_transaction
from src.backend_v2.storage.schema import (
    jobs,
    job_items,
    job_steps,
    operations,
    process_epochs,
    transient_requests,
)
from src.shared.model_catalog import ocr_model_ids
from src.shared.user_logging import inline_log_text, user_log

LOGGER = logging.getLogger("saber.worker.models")
_PADDLEOCR_VL = "paddleocr_vl"
# The CPU FP32 weights occupy about 3.6 GiB. Reserve room for inference as well.
_PADDLEOCR_VL_CPU_LOAD_MIB = 4608
_MODEL_TRANSITION_HEADROOM_MIB = int(DEFAULT_SCHEDULING_POLICY["minAvailableMemoryMiB"])


LOCAL_MODEL_JOB_STEPS = frozenset({"detect", "ocr", "color", "repair", "font_matching_local"})
ACTIVE_JOB_RUNTIME_STATUSES = frozenset(
    {"running"}
)


class ModelInferenceBusy(RuntimeError):
    """A manual release cannot interrupt a local model call."""


class WorkerCommandFenced(RuntimeError):
    """The Worker command belongs to a different process epoch."""


def _log_list(value: object) -> str:
    if not isinstance(value, list) or not value:
        return "-"
    return ",".join(str(item) for item in value)


def _reclaim_host_memory() -> None:
    gc.collect()
    if sys.platform == "linux":
        from ctypes import CDLL, c_size_t

        # glibc can keep freed tensor memory in its arenas after models are dropped.
        trim = getattr(CDLL(None), "malloc_trim", None)
        if trim is not None:
            trim(c_size_t(0))


class WorkerModelControlRepository:
    """Send the one supported process control through the Worker epoch row."""

    def __init__(self, engine: Engine) -> None:
        self.engine = engine

    def request_release(self) -> dict[str, object]:
        now = utcnow()
        with immediate_transaction(self.engine) as connection:
            if self._model_inference_active(connection):
                raise ModelInferenceBusy(
                    "local model inference is running; try again after the "
                    "current model step finishes"
                )
            worker = connection.execute(
                select(
                    process_epochs.c.id,
                    process_epochs.c.model_release_request_id,
                    process_epochs.c.model_release_handled_id,
                )
                .where(
                    process_epochs.c.role == "worker",
                    process_epochs.c.status == "active",
                )
                .order_by(process_epochs.c.created_at.desc())
                .limit(1)
            ).mappings().one_or_none()
            if worker is None:
                raise WorkerCommandFenced("no active Worker is available")
            active_request = worker["model_release_request_id"]
            if (
                active_request is not None
                and active_request != worker["model_release_handled_id"]
            ):
                return {
                    "commandId": str(active_request),
                    "kind": "release_models",
                    "status": "pending",
                }
            command_id = str(uuid.uuid4())
            connection.execute(
                update(process_epochs)
                .where(
                    process_epochs.c.id == worker["id"],
                    process_epochs.c.status == "active",
                )
                .values(
                    model_release_request_id=command_id,
                    model_release_result_json=None,
                    model_release_error_json=None,
                    updated_at=now,
                )
            )
        return {
            "commandId": command_id,
            "kind": "release_models",
            "status": "pending",
        }

    def claim_release(
        self,
        *,
        worker_epoch_id: str,
    ) -> dict[str, object] | None:
        with self.engine.connect() as connection:
            row = connection.execute(
                select(
                    process_epochs.c.model_release_request_id,
                    process_epochs.c.model_release_handled_id,
                )
                .where(
                    process_epochs.c.id == worker_epoch_id,
                    process_epochs.c.role == "worker",
                    process_epochs.c.status == "active",
                )
            ).mappings().one_or_none()
            if (
                row is None
                or row["model_release_request_id"] is None
                or row["model_release_request_id"]
                == row["model_release_handled_id"]
            ):
                return None
            return {
                "commandId": str(row["model_release_request_id"]),
                "kind": "release_models",
                "status": "running",
            }

    def complete(
        self,
        *,
        command_id: str,
        worker_epoch_id: str,
        result: Mapping[str, Any],
    ) -> None:
        self._finish(
            command_id=command_id,
            worker_epoch_id=worker_epoch_id,
            values={"result_json": _json(dict(result)), "error_json": None},
        )

    def fail(
        self,
        *,
        command_id: str,
        worker_epoch_id: str,
        message: str,
    ) -> None:
        self._finish(
            command_id=command_id,
            worker_epoch_id=worker_epoch_id,
            values={
                "result_json": None,
                "error_json": _json(
                    {"code": "MODEL_RELEASE_FAILED", "message": message}
                ),
            },
        )

    def runtime_busy(self) -> bool:
        with self.engine.connect() as connection:
            return bool(
                connection.execute(
                    select(
                        exists().where(
                            jobs.c.status.in_(ACTIVE_JOB_RUNTIME_STATUSES)
                        )
                    )
                ).scalar()
                or connection.execute(
                    select(
                        exists().where(
                            operations.c.executor_role == "worker",
                            operations.c.status == "running",
                        )
                    )
                ).scalar()
                or connection.execute(
                    select(
                        exists().where(
                            transient_requests.c.status == "running"
                        )
                    )
                ).scalar()
            )

    def model_inference_busy(self) -> bool:
        with self.engine.connect() as connection:
            return self._model_inference_active(connection)

    @staticmethod
    def _model_inference_active(connection: Any) -> bool:
        active_step = connection.execute(
            select(
                exists().where(
                    job_steps.c.status == "running",
                    job_steps.c.kind.in_(LOCAL_MODEL_JOB_STEPS),
                    job_steps.c.job_item_id == job_items.c.id,
                    job_items.c.job_id == jobs.c.id,
                    jobs.c.status.in_(ACTIVE_JOB_RUNTIME_STATUSES),
                )
            )
        ).scalar()
        active_operation = connection.execute(
            select(
                exists().where(
                    operations.c.executor_role == "worker",
                    operations.c.status == "running",
                )
            )
        ).scalar()
        active_transient = connection.execute(
            select(
                exists().where(
                    transient_requests.c.status == "running"
                )
            )
        ).scalar()
        return bool(active_step or active_operation or active_transient)

    def _finish(
        self,
        *,
        command_id: str,
        worker_epoch_id: str,
        values: Mapping[str, object],
    ) -> None:
        now = utcnow()
        with immediate_transaction(self.engine) as connection:
            release_result = values.get("result_json")
            release_error = values.get("error_json")
            changed = connection.execute(
                update(process_epochs)
                .where(
                    process_epochs.c.id == worker_epoch_id,
                    process_epochs.c.role == "worker",
                    process_epochs.c.status == "active",
                    process_epochs.c.model_release_request_id == command_id,
                )
                .values(
                    model_release_handled_id=command_id,
                    model_release_result_json=release_result,
                    model_release_error_json=release_error,
                    updated_at=now,
                )
            )
            if changed.rowcount != 1:
                raise WorkerCommandFenced(
                    "Worker model command is no longer owned by this epoch"
                )


class WorkerModelLifecycle:
    """Run model releases while preserving configured resident models."""

    def __init__(
        self,
        repository: WorkerModelControlRepository,
        *,
        worker_epoch_id: str,
        idle_timeout_seconds: float = 600,
        idle_timeout_provider: Callable[[], float] | None = None,
        release_callbacks: Sequence[Callable[[], object]] = (),
        resident_models: Sequence[str] = (),
        monotonic: Callable[[], float] = time.monotonic,
    ) -> None:
        self.repository = repository
        self.worker_epoch_id = worker_epoch_id
        self.idle_timeout_seconds = max(0.0, idle_timeout_seconds)
        self.idle_timeout_provider = idle_timeout_provider
        self.release_callbacks = tuple(release_callbacks)
        self.resident_models = normalize_resident_models(tuple(resident_models))
        self.monotonic = monotonic
        self.last_activity = monotonic()
        self.released_since_activity = False

    def note_activity(self) -> None:
        self.last_activity = self.monotonic()
        self.released_since_activity = False

    @cached_property
    def _paddle_uses_cpu(self) -> bool:
        import torch

        return not (torch.cuda.is_available() or torch.backends.mps.is_available())

    @staticmethod
    def _uses_paddle(config: Mapping[str, Any]) -> bool:
        ocr = config.get("ocr")
        return isinstance(ocr, Mapping) and _PADDLEOCR_VL in ocr_model_ids(ocr)

    @classmethod
    def stage_concurrency(cls, kind: str, config: Mapping[str, Any], requested: int) -> int:
        if requested == 1:
            return 1
        # PaddleOCR-VL stores active generation state on the model.
        if kind == "ocr" and cls._uses_paddle(config):
            return 1
        if kind == "detect":
            detector = config.get("detector", {})
            # CTD and YOLO reuse mutable inference state. DBNet can share its weights.
            if (
                detector.get("detector_type", "default") != "default"
                or detector.get("enable_aux_yolo_detection")
                or detector.get("enable_saber_yolo_refine")
            ):
                return 1
        if kind == "repair":
            repair = config.get("inpainting", {})
            # FLUX.3 owns a single subprocess slot; regional LaMA adjusts the cuFFT cache.
            if repair.get("method") == "flux3" or (
                repair.get("method") == "lama" and repair.get("regional_inpainting")
            ):
                return 1
        return requested

    def model_concurrency(self, config: Mapping[str, Any], requested: int) -> int:
        if (
            requested > 1
            and (
                loaded_local_model_device(_PADDLEOCR_VL) == "cpu"
                or (self._uses_paddle(config) and self._paddle_uses_cpu)
            )
            and available_memory_mib() < _PADDLEOCR_VL_CPU_LOAD_MIB + _MODEL_TRANSITION_HEADROOM_MIB
        ):
            # CPU PaddleOCR-VL and the other model steps share the same host RAM.
            return 1
        return requested

    def prepare_model_step(self, kind: str, config: Mapping[str, Any]) -> None:
        """Make room for the next model while the Worker owns the inference slot."""
        paddle_loaded_on_cpu = loaded_local_model_device(_PADDLEOCR_VL) == "cpu"
        if kind == "ocr" and self._uses_paddle(config):
            if (
                not paddle_loaded_on_cpu
                and self._paddle_uses_cpu
                and available_memory_mib() < _PADDLEOCR_VL_CPU_LOAD_MIB
            ):
                result = unload_loaded_models(resident_models=self.resident_models)
                if result["released"]:
                    user_log(
                        "system",
                        "为 CPU PaddleOCR-VL 释放闲置模型｜" + _log_list(result["released"]),
                    )
            return
        if (
            paddle_loaded_on_cpu
            and _PADDLEOCR_VL not in self.resident_models
            and available_memory_mib() < _MODEL_TRANSITION_HEADROOM_MIB
            and release_loaded_local_model(_PADDLEOCR_VL)
        ):
            _reclaim_host_memory()
            user_log("system", "CPU 内存不足，已释放闲置的 PaddleOCR-VL")

    def run_pending_release(self) -> bool:
        if self.repository.model_inference_busy():
            return False
        command = self.repository.claim_release(
            worker_epoch_id=self.worker_epoch_id
        )
        if command is None:
            return False
        command_id = str(command["commandId"])
        LOGGER.debug("开始执行手动模型释放：command=%s", command_id[:8])
        user_log("system", "正在释放本地模型与运行时缓存")
        try:
            result = unload_loaded_models(
                release_callbacks=self.release_callbacks,
                resident_models=self.resident_models,
            )
        except Exception as exc:
            LOGGER.debug("手动模型释放失败：command=%s", command_id[:8], exc_info=True)
            user_log(
                "error",
                f"本地模型释放失败｜{inline_log_text(exc)}",
            )
            self.repository.fail(
                command_id=command_id,
                worker_epoch_id=self.worker_epoch_id,
                message=str(exc),
            )
        else:
            # A transient SQLite lock leaves the request pending, so the next
            # scheduler pass can safely repeat this idempotent cache release.
            self.repository.complete(
                command_id=command_id,
                worker_epoch_id=self.worker_epoch_id,
                result=result,
            )
            user_log(
                "system",
                f"本地模型与缓存已释放｜{_log_list(result.get('released'))}"
                + (
                    f"｜常驻模型已保留 {_log_list(result.get('retained'))}"
                    if result.get("retained")
                    else ""
                ),
            )
        self.last_activity = self.monotonic()
        self.released_since_activity = True
        return True

    def release_if_idle(self) -> bool:
        if self.released_since_activity:
            return False
        if (
            self.monotonic() - self.last_activity
            < self._idle_timeout_seconds()
        ):
            return False
        if self.repository.runtime_busy():
            self.note_activity()
            return False
        result = unload_loaded_models(
            release_callbacks=self.release_callbacks,
            resident_models=self.resident_models,
        )
        user_log(
            "system",
            f"空闲 {self.monotonic() - self.last_activity:.0f} 秒，"
            "已自动释放非驻留本地模型与缓存"
            + (
                f"｜常驻模型已保留 {_log_list(result.get('retained'))}"
                if result.get("retained")
                else ""
            ),
        )
        self.released_since_activity = True
        return True

    def release_for_memory_pressure(self) -> bool:
        """Release caches once at a safe boundary before delaying new work."""

        if self.released_since_activity or self.repository.model_inference_busy():
            return False
        result = unload_loaded_models(
            release_callbacks=self.release_callbacks,
            resident_models=self.resident_models,
        )
        user_log(
            "warning",
            "可用内存低于安全阈值，已释放非驻留本地模型与运行时缓存"
            + (
                f"｜常驻模型已保留 {_log_list(result.get('retained'))}"
                if result.get("retained")
                else ""
            ),
        )
        self.released_since_activity = True
        return True

    def _idle_timeout_seconds(self) -> float:
        if self.idle_timeout_provider is None:
            return self.idle_timeout_seconds
        value = self.idle_timeout_provider()
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise RuntimeError("model idle timeout must be numeric")
        return max(0.0, float(value))


def unload_loaded_models(
    *,
    release_callbacks: Sequence[Callable[[], object]] = (),
    resident_models: Sequence[str] = (),
) -> dict[str, object]:
    """Unload imported non-resident models and process-local runtime caches."""

    released: list[str] = []
    failures: list[str] = []
    retained = normalize_resident_models(tuple(resident_models))
    retained_set = set(retained)
    for model_id in LOCAL_MODEL_IDS:
        if model_id in retained_set:
            continue
        try:
            if release_loaded_local_model(model_id):
                released.append(model_id)
        except Exception as exc:
            failures.append(f"{model_id}: {exc}")
    for index, callback in enumerate(release_callbacks):
        label = f"runtime_cache_{index + 1}"
        try:
            callback()
            released.append(label)
        except Exception as exc:
            failures.append(f"{label}: {exc}")
    _reclaim_host_memory()
    torch_module = sys.modules.get("torch")
    cuda = getattr(torch_module, "cuda", None)
    if cuda is not None and callable(getattr(cuda, "is_available", None)):
        if cuda.is_available():
            cuda.empty_cache()
    if failures:
        raise RuntimeError(
            "some model caches could not be released: "
            + "; ".join(failures)
        )
    return {
        "released": released,
        "releasedCount": len(released),
        "retained": list(retained),
    }
