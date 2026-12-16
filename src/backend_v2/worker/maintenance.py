"""Worker-owned periodic storage and vector reconciliation."""

from __future__ import annotations

from datetime import datetime, timedelta
import logging
from pathlib import Path
import re
import shutil
import time
from typing import Callable

from sqlalchemy import Engine, delete, exists, func, or_, select, tuple_

from src.backend_v2.browser_extension.retention import cleanup_expired_browser_sessions
from src.backend_v2.font_matching.config import CACHE_DIRECTORY
from src.backend_v2.insight.derived import InsightVectorStore
from src.backend_v2.insight.gc import InsightReachabilityGarbageCollector
from src.backend_v2.insight.qa import TransientRequestRepository
from src.backend_v2.jobs.repository import JobQueueRepository, decode_job_config
from src.backend_v2.plugins.repository import PluginRegistry
from src.backend_v2.storage.assets import AssetStorageService
from src.backend_v2.storage.database import immediate_transaction
from src.backend_v2.storage.schema import (
    NONTERMINAL_JOB_STATUSES,
    idempotency_records,
    job_artifacts,
    jobs,
    operation_artifacts,
    operations,
    web_import_drafts,
)
from src.backend_v2.timestamps import utcnow
from src.shared.user_logging import user_log
from src.storage_migrator.control import reject_links
from src.storage_migrator.contracts import StorageError
from src.storage_migrator.paths import filesystem_path


LOGGER = logging.getLogger(__name__)

TERMINAL_OPERATION_STATUSES = ("completed", "failed", "cancelled")
OPERATION_RETENTION = timedelta(days=30)
FONT_MATCH_CACHE_RETENTION = timedelta(days=30)
MAINTENANCE_DELETE_LIMIT = 500


class WorkerMaintenance:
    """Run idle maintenance and lightweight browser cleanup at worker safe points."""

    def __init__(
        self,
        *,
        data_root: Path,
        engine: Engine,
        interval_seconds: float = 600,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if interval_seconds <= 0:
            raise ValueError("maintenance interval must be positive")
        self.data_root = data_root.resolve()
        self.storage = AssetStorageService(data_root, engine)
        self.vector_store = InsightVectorStore(data_root)
        self.insight_gc = InsightReachabilityGarbageCollector(engine)
        self.transient_requests = TransientRequestRepository(engine)
        self.jobs = JobQueueRepository(engine)
        self.plugins = PluginRegistry(data_root=data_root, engine=engine)
        self.engine = engine
        self.interval_seconds = interval_seconds
        self.clock = clock
        self._next_run = 0.0
        self._next_browser_cleanup = 0.0

    def run_browser_cleanup_if_due(self) -> bool:
        now = self.clock()
        if now < self._next_browser_cleanup:
            return False
        self._next_browser_cleanup = now + 5
        return bool(self._prune_browser_sessions())

    def run_if_due(self, *, force: bool = False) -> bool:
        now = self.clock()
        if not force and now < self._next_run:
            return False
        started_at = time.monotonic()
        LOGGER.debug("Worker 后台维护开始")
        errors: list[str] = []
        actions = (
            ("恢复存储事务", self.storage.recover_journal),
            ("清理导入临时文件", self._prune_import_temp),
            ("清理插件任务临时目录", self._prune_plugin_worktrees),
            ("清理过期字体匹配缓存", self._prune_font_match_cache),
            ("清理任务历史", self.jobs.prune_history),
            ("清理过期网页漫画任务", self._prune_browser_sessions),
            ("清理过期下载文件", self._prune_expired_artifacts),
            ("清理已结束即时操作", self._prune_terminal_operations),
            ("清理已卸载插件", self.plugins.collect_uninstalled_plugins),
            ("清理幂等请求记录", self._prune_idempotency_records),
            ("清理漫画分析数据", self.insight_gc.collect),
            ("清理未引用资源", self.storage.collect_garbage),
            ("核对孤立资源", self.storage.reconcile_orphan_objects),
            ("清理临时问答请求", self.transient_requests.prune),
            (
                "清理孤立向量集合",
                lambda: self.vector_store.collect_orphan_collections(self.engine),
            ),
        )
        for name, action in actions:
            try:
                result = action()
                LOGGER.debug("后台维护完成：action=%s result=%s", name, result)
            except Exception:
                errors.append(name)
                LOGGER.exception("Worker maintenance action failed: %s", name)
        self._next_run = now + self.interval_seconds
        if errors:
            LOGGER.warning(
                "Worker 后台维护结束：duration=%.2fs failed=%s",
                time.monotonic() - started_at,
                ",".join(errors),
            )
            user_log(
                "warning",
                f"后台维护部分失败｜{'、'.join(errors)}｜将在下一轮重试",
            )
        else:
            LOGGER.debug(
                "Worker 后台维护结束：duration=%.2fs",
                time.monotonic() - started_at,
            )
        return True

    def _prune_browser_sessions(self) -> int:
        return cleanup_expired_browser_sessions(self.engine, data_root=self.data_root)

    def _prune_font_match_cache(self) -> int:
        """Expire legacy M7 scratch files only. Font archives live outside runtime."""
        root = filesystem_path(self.data_root / CACHE_DIRECTORY)
        reject_links(root.parent)
        reject_links(root)
        if not root.is_dir():
            return 0
        cutoff = (utcnow() - FONT_MATCH_CACHE_RETENTION).timestamp()
        removed = 0
        for owner in root.iterdir():
            try:
                reject_links(owner)
            except StorageError:
                continue
            if not owner.is_dir():
                continue
            for kind, suffix in (("samples", ".png"), ("profiles", ".json")):
                directory = owner / kind
                try:
                    reject_links(directory)
                except StorageError:
                    continue
                if not directory.is_dir():
                    continue
                for path in directory.glob(f"*{suffix}"):
                    if not re.fullmatch(r"[0-9a-f]{64}", path.stem):
                        continue
                    try:
                        reject_links(path)
                        if path.is_file() and path.stat().st_mtime <= cutoff:
                            path.unlink()
                            removed += 1
                    except (FileNotFoundError, StorageError):
                        continue
                    if removed == MAINTENANCE_DELETE_LIMIT:
                        return removed
        return removed

    def _prune_expired_artifacts(self) -> dict[str, int]:
        now = utcnow()
        with immediate_transaction(self.engine) as connection:
            job_keys = list(
                connection.execute(
                    select(job_artifacts.c.job_id, job_artifacts.c.kind)
                    .where(job_artifacts.c.expires_at <= now)
                    .order_by(job_artifacts.c.expires_at)
                    .limit(MAINTENANCE_DELETE_LIMIT)
                )
            )
            if job_keys:
                connection.execute(
                    delete(job_artifacts).where(
                        tuple_(job_artifacts.c.job_id, job_artifacts.c.kind).in_(
                            job_keys
                        )
                    )
                )
            operation_keys = list(
                connection.execute(
                    select(
                        operation_artifacts.c.operation_id,
                        operation_artifacts.c.kind,
                    )
                    .where(operation_artifacts.c.expires_at <= now)
                    .order_by(operation_artifacts.c.expires_at)
                    .limit(MAINTENANCE_DELETE_LIMIT)
                )
            )
            if operation_keys:
                connection.execute(
                    delete(operation_artifacts).where(
                        tuple_(
                            operation_artifacts.c.operation_id,
                            operation_artifacts.c.kind,
                        ).in_(operation_keys)
                    )
                )
        return {
            "jobArtifacts": len(job_keys),
            "operationArtifacts": len(operation_keys),
        }

    def _prune_terminal_operations(self) -> int:
        now = utcnow()
        cutoff = now - OPERATION_RETENTION
        with immediate_transaction(self.engine) as connection:
            operation_ids = [
                str(value)
                for value in connection.execute(
                    select(operations.c.id)
                    .where(
                        operations.c.status.in_(TERMINAL_OPERATION_STATUSES),
                        func.coalesce(
                            operations.c.finished_at,
                            operations.c.updated_at,
                            operations.c.created_at,
                        )
                        <= cutoff,
                        ~exists(
                            select(operation_artifacts.c.operation_id).where(
                                operation_artifacts.c.operation_id
                                == operations.c.id,
                                or_(
                                    operation_artifacts.c.expires_at.is_(None),
                                    operation_artifacts.c.expires_at > now,
                                ),
                            )
                        ),
                        ~exists(
                            select(idempotency_records.c.key).where(
                                idempotency_records.c.resource_type
                                == "operation",
                                idempotency_records.c.resource_id
                                == operations.c.id,
                                idempotency_records.c.expires_at > now,
                            )
                        ),
                    )
                    .order_by(
                        func.coalesce(
                            operations.c.finished_at,
                            operations.c.updated_at,
                            operations.c.created_at,
                        ),
                        operations.c.id,
                    )
                    .limit(MAINTENANCE_DELETE_LIMIT)
                ).scalars()
            ]
            if operation_ids:
                connection.execute(
                    delete(operations).where(operations.c.id.in_(operation_ids))
                )
        return len(operation_ids)

    def _prune_idempotency_records(self) -> int:
        now = utcnow()
        active_operation = operations.alias("active_idempotent_operation")
        active_batch_job = jobs.alias("active_idempotent_batch_job")
        active_draft_job = jobs.alias("active_idempotent_draft_job")
        linked_draft = web_import_drafts.alias("idempotent_web_import_draft")
        with immediate_transaction(self.engine) as connection:
            protected = or_(
                exists(
                    select(active_operation.c.id).where(
                        idempotency_records.c.resource_type == "operation",
                        active_operation.c.id == idempotency_records.c.resource_id,
                        active_operation.c.status.in_(("pending", "running")),
                    )
                ),
                exists(
                    select(active_batch_job.c.id).where(
                        idempotency_records.c.resource_type == "job_batch",
                        active_batch_job.c.batch_id
                        == idempotency_records.c.resource_id,
                        active_batch_job.c.status.in_(NONTERMINAL_JOB_STATUSES),
                    )
                ),
                exists(
                    select(linked_draft.c.id).where(
                        idempotency_records.c.resource_type
                        == "web_import_draft",
                        linked_draft.c.id == idempotency_records.c.resource_id,
                        or_(
                            linked_draft.c.expires_at > now,
                            exists(
                                select(active_draft_job.c.id).where(
                                    active_draft_job.c.web_import_draft_id
                                    == linked_draft.c.id,
                                    active_draft_job.c.status.in_(
                                        NONTERMINAL_JOB_STATUSES
                                    ),
                                )
                            ),
                        ),
                    )
                ),
            )
            keys = list(
                connection.execute(
                    select(
                        idempotency_records.c.owner_user_id,
                        idempotency_records.c.scope,
                        idempotency_records.c.key,
                    )
                    .where(
                        idempotency_records.c.expires_at <= now,
                        ~protected,
                    )
                    .order_by(idempotency_records.c.expires_at)
                    .limit(MAINTENANCE_DELETE_LIMIT)
                )
            )
            if keys:
                connection.execute(
                    delete(idempotency_records).where(
                        tuple_(
                            idempotency_records.c.owner_user_id,
                            idempotency_records.c.scope,
                            idempotency_records.c.key,
                        ).in_(keys),
                        idempotency_records.c.expires_at <= now,
                        ~protected,
                    )
                )
        return len(keys)

    def _prune_import_temp(self) -> dict[str, int]:
        now = utcnow()
        removed_drafts = self._prune_web_import_drafts(now)
        removed_containers = self._prune_container_inputs(now)
        return {
            "webImportDrafts": removed_drafts,
            "containerInputs": removed_containers,
        }

    def _prune_plugin_worktrees(self) -> int:
        with self.engine.connect() as connection:
            protected_job_ids = {
                str(value)
                for value in connection.execute(
                    select(jobs.c.id).where(
                        jobs.c.status.in_(NONTERMINAL_JOB_STATUSES)
                    )
                ).scalars()
            }

        root = (self.data_root / "temp" / "jobs").resolve()
        if not root.is_dir():
            return 0
        cutoff = time.time() - timedelta(hours=24).total_seconds()
        removed = 0
        for job_dir in root.iterdir():
            if not job_dir.is_dir() or job_dir.name in protected_job_ids:
                continue
            try:
                resolved_job_dir = job_dir.resolve()
                resolved_job_dir.relative_to(root)
                worktree = (resolved_job_dir / "plugin-worktree").resolve()
                worktree.relative_to(resolved_job_dir)
            except (OSError, ValueError):
                continue
            if not worktree.is_dir() or worktree.stat().st_mtime > cutoff:
                continue
            try:
                shutil.rmtree(worktree)
                try:
                    resolved_job_dir.rmdir()
                except OSError:
                    pass
            except OSError:
                LOGGER.warning(
                    "无法删除过期插件任务临时目录，下次维护重试：%s",
                    worktree,
                )
                continue
            removed += 1
        return removed

    def _prune_web_import_drafts(self, now: datetime) -> int:
        with immediate_transaction(self.engine) as connection:
            expired_ids = [
                str(value)
                for value in connection.execute(
                    select(web_import_drafts.c.id).where(
                        web_import_drafts.c.expires_at <= now,
                        ~exists(
                            select(jobs.c.id).where(
                                jobs.c.web_import_draft_id
                                == web_import_drafts.c.id,
                                jobs.c.status.in_(NONTERMINAL_JOB_STATUSES),
                            )
                        ),
                    )
                ).scalars()
            ]
            if expired_ids:
                connection.execute(
                    delete(web_import_drafts).where(
                        web_import_drafts.c.id.in_(expired_ids)
                    )
                )
            live_ids = {
                str(value)
                for value in connection.execute(
                    select(web_import_drafts.c.id)
                ).scalars()
            }

        root = self.data_root / "temp" / "web-import"
        for draft_id in expired_ids:
            shutil.rmtree(root / draft_id, ignore_errors=True)
        cutoff = time.time() - timedelta(hours=24).total_seconds()
        if root.is_dir():
            for child in root.iterdir():
                if (
                    child.is_dir()
                    and child.name not in live_ids
                    and child.stat().st_mtime <= cutoff
                ):
                    shutil.rmtree(child, ignore_errors=True)
        return len(expired_ids)

    def _prune_container_inputs(self, now: datetime) -> int:
        with self.engine.connect() as connection:
            rows = list(
                connection.execute(
                    select(
                        jobs.c.status,
                        jobs.c.config_json,
                        jobs.c.finished_at,
                        jobs.c.updated_at,
                    ).where(jobs.c.kind == "container_import")
                ).mappings()
            )

        root = (self.data_root / "temp" / "container-import").resolve()
        protected: set[Path] = set()
        deadlines: dict[Path, datetime] = {}
        for row in rows:
            config = decode_job_config(row)
            for key in ("containerRelativePath", "extractedRelativePath"):
                value = config.get(key)
                if not isinstance(value, str) or not value:
                    continue
                path = (self.data_root / value).resolve()
                try:
                    path.relative_to(root)
                except ValueError:
                    continue
                if path == root:
                    continue
                if str(row["status"]) in NONTERMINAL_JOB_STATUSES:
                    protected.add(path)
                    continue
                finished_at = row["finished_at"] or row["updated_at"]
                deadline = finished_at + timedelta(hours=24)
                previous = deadlines.get(path)
                if previous is None or deadline > previous:
                    deadlines[path] = deadline

        removed = 0
        cutoff = time.time() - timedelta(hours=24).total_seconds()
        if not root.is_dir():
            return removed
        for child in root.iterdir():
            path = child.resolve()
            if path in protected:
                continue
            deadline = deadlines.get(path)
            if deadline is not None:
                if deadline > now:
                    continue
            elif child.stat().st_mtime > cutoff:
                continue
            try:
                if child.is_dir():
                    shutil.rmtree(child)
                else:
                    child.unlink(missing_ok=True)
            except OSError:
                LOGGER.warning(
                    "无法删除过期导入临时文件，下次维护重试：%s",
                    child,
                )
                continue
            removed += 1
        return removed
