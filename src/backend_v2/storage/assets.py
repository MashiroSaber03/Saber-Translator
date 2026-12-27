"""Immutable object storage with crash journal, integrity scan, and two-pass GC."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import hashlib
import os
from pathlib import Path, PurePosixPath
import re
from typing import BinaryIO
import uuid

from flask import current_app, has_request_context
from sqlalchemy import Engine, and_, delete, exists, func, insert, or_, select, update
from sqlalchemy.engine import Connection
from sqlalchemy.sql import ColumnElement, FromClause

from src.backend_v2.auth.ownership import effective_owner_id
from src.backend_v2.runtime_profile import resolve_runtime_profile
from src.backend_v2.timestamps import utcnow as _utcnow
from src.backend_v2.storage.database import immediate_transaction
from src.backend_v2.storage.font_files import private_font_bytes
from src.backend_v2.storage.schema import (
    assets,
    continuation_image_versions,
    metadata,
    object_commit_journal,
    platform_config,
)


_EXTENSION_PATTERN = re.compile(r"^[a-z0-9]{1,12}$")
ASSET_GC_BATCH_LIMIT = 500


def is_image_translation_pointer(pointer: FromClause) -> ColumnElement[bool]:
    """A direct translation depends on the source asset without an editor document revision."""
    return and_(
        pointer.c.role == "translated",
        pointer.c.parent_asset_id.is_not(None),
        pointer.c.input_document_revision.is_(None),
    )


class AssetQuotaExceeded(RuntimeError):
    """The authenticated user's persistent asset quota would be exceeded."""

    def __init__(self, *, used_bytes: int, quota_bytes: int, incoming_bytes: int) -> None:
        super().__init__("资产空间不足，请删除旧资产或联系管理员调整额度")
        self.used_bytes = used_bytes
        self.quota_bytes = quota_bytes
        self.incoming_bytes = incoming_bytes


@dataclass(frozen=True, slots=True)
class AssetQuotaBudget:
    """One user's current persistent-asset allowance for an incoming stream."""

    used_bytes: int
    quota_bytes: int

    def check(self, incoming_bytes: int) -> None:
        if self.used_bytes + incoming_bytes > self.quota_bytes:
            raise AssetQuotaExceeded(
                used_bytes=self.used_bytes,
                quota_bytes=self.quota_bytes,
                incoming_bytes=incoming_bytes,
            )


def _quota_is_enforced() -> bool:
    if has_request_context():
        return str(current_app.config.get("SABER_V2_PROFILE", "local")) == "public"
    return resolve_runtime_profile().enforce_asset_quota


@dataclass(frozen=True, slots=True)
class AssetRecord:
    id: str
    relative_path: str
    mime_type: str
    checksum: str
    byte_size: int
    width: int | None
    height: int | None


@dataclass(frozen=True, slots=True)
class IntegrityScanResult:
    checked: int
    missing: int
    restored: int


@dataclass(frozen=True, slots=True)
class GarbageCollectionResult:
    marked: int
    deleted_rows: int
    deleted_files: int


@dataclass(frozen=True, slots=True)
class OrphanObjectReconciliationResult:
    scanned: int
    deleted: int
    protected: int
    grace_retained: int


class AssetStorageService:
    def __init__(self, data_root: Path, engine: Engine) -> None:
        self.data_root = data_root.resolve()
        self.objects_root = self.data_root / "objects"
        self.staging_root = self.data_root / "temp" / "staging"
        self.engine = engine
        self.objects_root.mkdir(parents=True, exist_ok=True)
        self.staging_root.mkdir(parents=True, exist_ok=True)

    def publish_bytes(
        self,
        payload: bytes,
        *,
        extension: str,
        mime_type: str,
        width: int | None = None,
        height: int | None = None,
        bind: Callable[[object, str], None] | None = None,
        failpoint: Callable[[str], None] | None = None,
        connection=None,
    ) -> AssetRecord:
        from io import BytesIO

        with BytesIO(payload) as source:
            return self.publish_stream(
                source,
                extension=extension,
                mime_type=mime_type,
                width=width,
                height=height,
                bind=bind,
                failpoint=failpoint,
                connection=connection,
            )

    def get_record(self, asset_id: str) -> AssetRecord | None:
        with self.engine.connect() as connection:
            row = connection.execute(
                select(
                    assets.c.id,
                    assets.c.relative_path,
                    assets.c.mime_type,
                    assets.c.checksum,
                    assets.c.byte_size,
                    assets.c.width,
                    assets.c.height,
                ).where(assets.c.id == asset_id)
            ).mappings().one_or_none()
        if row is None:
            return None
        return AssetRecord(
            id=str(row["id"]),
            relative_path=str(row["relative_path"]),
            mime_type=str(row["mime_type"]),
            checksum=str(row["checksum"]),
            byte_size=int(row["byte_size"]),
            width=int(row["width"]) if row["width"] is not None else None,
            height=int(row["height"]) if row["height"] is not None else None,
        )

    def upload_budget(
        self,
        owner_user_id: str | None = None,
    ) -> AssetQuotaBudget | None:
        """Return the public-profile quota snapshot used while receiving an asset."""

        if not _quota_is_enforced():
            return None
        owner = owner_user_id or effective_owner_id()
        with self.engine.connect() as connection:
            quota_bytes, used_bytes = self._quota_state(connection, owner)
        return AssetQuotaBudget(
            used_bytes=used_bytes,
            quota_bytes=quota_bytes,
        )

    def publish_stream(
        self,
        source: BinaryIO,
        *,
        extension: str,
        mime_type: str,
        width: int | None = None,
        height: int | None = None,
        bind: Callable[[object, str], None] | None = None,
        failpoint: Callable[[str], None] | None = None,
        connection=None,
    ) -> AssetRecord:
        canonical_extension = extension.lower().lstrip(".")
        if not _EXTENSION_PATTERN.fullmatch(canonical_extension):
            raise ValueError("asset extension must contain only 1-12 lowercase letters/digits")
        if not mime_type or "/" not in mime_type:
            raise ValueError("a concrete MIME type is required")
        if (width is None) != (height is None):
            raise ValueError("asset width and height must be provided together")
        if (
            width is not None
            and height is not None
            and (width < 1 or height < 1)
        ):
            raise ValueError("asset dimensions must be positive")

        from contextlib import nullcontext

        # A document and its derived asset pointers may be committed by the
        # caller's existing transaction. Rollback leaves only an unreferenced
        # object, which the normal orphan reconciliation already collects.
        transaction = (lambda: nullcontext(connection)) if connection is not None else self.engine.begin
        atomic = (lambda: nullcontext(connection)) if connection is not None else lambda: immediate_transaction(self.engine)
        owner_user_id = effective_owner_id()
        upload_budget = self.upload_budget(owner_user_id)

        asset_id = str(uuid.uuid4())
        relative_path = f"objects/{asset_id[:2]}/{asset_id}.{canonical_extension}"
        staging_relative_path = f"temp/staging/{asset_id}.part"
        staging_path = self.resolve_relative_path(staging_relative_path)
        final_path = self.resolve_relative_path(relative_path)
        staging_path.parent.mkdir(parents=True, exist_ok=True)
        final_path.parent.mkdir(parents=True, exist_ok=True)

        digest = hashlib.sha256()
        byte_size = 0
        try:
            with staging_path.open("xb") as output:
                while True:
                    chunk = source.read(1024 * 1024)
                    if not chunk:
                        break
                    incoming_bytes = byte_size + len(chunk)
                    if upload_budget is not None:
                        upload_budget.check(incoming_bytes)
                    output.write(chunk)
                    digest.update(chunk)
                    byte_size = incoming_bytes
                output.flush()
                os.fsync(output.fileno())
        except BaseException:
            staging_path.unlink(missing_ok=True)
            raise
        self._hit(failpoint, "staging_fsynced")

        record = AssetRecord(
            id=asset_id,
            relative_path=relative_path,
            mime_type=mime_type,
            checksum=digest.hexdigest(),
            byte_size=byte_size,
            width=width,
            height=height,
        )
        with transaction() as connection:
            connection.execute(
                insert(object_commit_journal).values(
                    asset_id=asset_id,
                    staging_relative_path=staging_relative_path,
                    final_relative_path=relative_path,
                    state="staged",
                )
            )
        self._hit(failpoint, "journal_staged")

        os.replace(staging_path, final_path)
        self._fsync_directory(final_path.parent)
        self._hit(failpoint, "file_published")

        with transaction() as connection:
            connection.execute(
                update(object_commit_journal)
                .where(
                    object_commit_journal.c.asset_id == asset_id,
                    object_commit_journal.c.state == "staged",
                )
                .values(state="file_published")
            )
        self._hit(failpoint, "journal_file_published")

        try:
            with atomic() as connection:
                if upload_budget is not None:
                    quota_bytes, used_bytes = self._quota_state(
                        connection,
                        owner_user_id,
                    )
                    if used_bytes + record.byte_size > quota_bytes:
                        raise AssetQuotaExceeded(
                            used_bytes=used_bytes,
                            quota_bytes=quota_bytes,
                            incoming_bytes=record.byte_size,
                        )
                connection.execute(
                    insert(assets).values(
                        id=record.id,
                        owner_user_id=owner_user_id,
                        relative_path=record.relative_path,
                        mime_type=record.mime_type,
                        checksum=record.checksum,
                        byte_size=record.byte_size,
                        width=record.width,
                        height=record.height,
                    )
                )
                if bind is not None:
                    bind(connection, asset_id)
                self._hit(failpoint, "database_before_commit")
                connection.execute(
                    delete(object_commit_journal).where(
                        object_commit_journal.c.asset_id == asset_id
                    )
                )
        except AssetQuotaExceeded:
            final_path.unlink(missing_ok=True)
            with transaction() as connection:
                connection.execute(
                    delete(object_commit_journal).where(
                        object_commit_journal.c.asset_id == asset_id
                    )
                )
            raise
        self._hit(failpoint, "database_committed")
        return record

    @staticmethod
    def _quota_state(
        connection: Connection,
        owner_user_id: str,
    ) -> tuple[int, int]:
        quota_bytes = int(
            connection.execute(
                select(platform_config.c.asset_quota_bytes).where(
                    platform_config.c.singleton_id == 1
                )
            ).scalar_one()
        )
        used_bytes = int(
            connection.execute(
                select(func.coalesce(func.sum(assets.c.byte_size), 0)).where(
                    assets.c.owner_user_id == owner_user_id,
                    assets.c.integrity_status == "ok",
                )
            ).scalar_one()
        )
        used_bytes += private_font_bytes(Path(connection.engine.url.database).parent, owner_user_id)
        return quota_bytes, used_bytes

    @staticmethod
    def _hit(failpoint: Callable[[str], None] | None, point: str) -> None:
        if failpoint is not None:
            failpoint(point)

    def resolve_relative_path(self, relative_path: str) -> Path:
        pure_path = PurePosixPath(relative_path)
        if pure_path.is_absolute() or ".." in pure_path.parts or not pure_path.parts:
            raise ValueError("stored asset paths must be normalized data-root-relative paths")
        candidate = (self.data_root / Path(*pure_path.parts)).resolve()
        try:
            candidate.relative_to(self.data_root)
        except ValueError as exc:
            raise ValueError("stored path escapes the v2 data root") from exc
        return candidate

    @staticmethod
    def _fsync_directory(directory: Path) -> None:
        if os.name == "nt":
            return
        descriptor = os.open(directory, os.O_RDONLY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)

    def recover_journal(self, *, orphan_grace_seconds: int = 3600) -> int:
        now = _utcnow()
        recovered = 0
        with self.engine.connect() as connection:
            rows = list(connection.execute(select(object_commit_journal)).mappings())

        for row in rows:
            asset_id = str(row["asset_id"])
            staging_path = self.resolve_relative_path(str(row["staging_relative_path"]))
            final_path = self.resolve_relative_path(str(row["final_relative_path"]))
            created_at = row["created_at"]
            if isinstance(created_at, str):
                created_at = datetime.fromisoformat(created_at)
            expired = created_at <= now - timedelta(seconds=orphan_grace_seconds)
            with self.engine.connect() as connection:
                database_has_asset = (
                    connection.execute(
                        select(assets.c.id).where(assets.c.id == asset_id)
                    ).scalar_one_or_none()
                    is not None
                )

            if database_has_asset:
                if not final_path.exists() and staging_path.exists():
                    final_path.parent.mkdir(parents=True, exist_ok=True)
                    os.replace(staging_path, final_path)
                    self._fsync_directory(final_path.parent)
                with self.engine.begin() as connection:
                    connection.execute(
                        update(assets)
                        .where(assets.c.id == asset_id)
                        .values(
                            integrity_status=(
                                "ok" if final_path.exists() else "missing"
                            ),
                            updated_at=now,
                        )
                    )
                    connection.execute(
                        delete(object_commit_journal).where(
                            object_commit_journal.c.asset_id == asset_id
                        )
                    )
                staging_path.unlink(missing_ok=True)
                recovered += 1
                continue

            if not expired:
                continue

            staging_path.unlink(missing_ok=True)
            final_path.unlink(missing_ok=True)
            with self.engine.begin() as connection:
                connection.execute(
                    delete(object_commit_journal).where(
                        object_commit_journal.c.asset_id == asset_id
                    )
                )
            recovered += 1
        referenced_staging = {
            str(row["staging_relative_path"])
            for row in rows
        }
        cutoff_timestamp = (
            now - timedelta(seconds=orphan_grace_seconds)
        ).replace(tzinfo=timezone.utc).timestamp()
        for staging_path in self.staging_root.glob("*.part"):
            relative_path = staging_path.relative_to(self.data_root).as_posix()
            if relative_path in referenced_staging:
                continue
            if (
                orphan_grace_seconds == 0
                or staging_path.stat().st_mtime <= cutoff_timestamp
            ):
                staging_path.unlink(missing_ok=True)
                recovered += 1
        return recovered

    def scan_integrity(self) -> IntegrityScanResult:
        checked = missing = restored = 0
        with self.engine.connect() as connection:
            rows = list(
                connection.execute(
                    select(
                        assets.c.id,
                        assets.c.relative_path,
                        assets.c.integrity_status,
                    )
                ).mappings()
            )
        with self.engine.begin() as connection:
            for row in rows:
                checked += 1
                exists = self.resolve_relative_path(str(row["relative_path"])).is_file()
                desired = "ok" if exists else "missing"
                if desired == "missing":
                    missing += 1
                if desired == "ok" and row["integrity_status"] == "missing":
                    restored += 1
                if desired != row["integrity_status"]:
                    connection.execute(
                        update(assets)
                        .where(assets.c.id == row["id"])
                        .values(integrity_status=desired, updated_at=_utcnow())
                    )
        return IntegrityScanResult(checked=checked, missing=missing, restored=restored)

    def reconcile_orphan_objects(
        self,
        *,
        grace_seconds: int = 3600,
    ) -> OrphanObjectReconciliationResult:
        """Remove old object files that have neither a DB row nor a journal.

        Asset-row GC and physical object reconciliation are deliberately
        separate: a crash after ``os.replace`` but before the asset transaction
        can leave a file that never had an ``assets`` row and therefore cannot
        be discovered by SQL-only GC.
        """

        if grace_seconds < 0:
            raise ValueError("grace_seconds must be nonnegative")
        current_time = _utcnow()
        cutoff_timestamp = (
            current_time - timedelta(seconds=grace_seconds)
        ).replace(tzinfo=timezone.utc).timestamp()
        with self.engine.connect() as connection:
            asset_paths = {
                str(value)
                for value in connection.execute(
                    select(assets.c.relative_path)
                ).scalars()
            }
            journal_paths = {
                str(value)
                for value in connection.execute(
                    select(object_commit_journal.c.final_relative_path)
                ).scalars()
            }
        protected_paths = asset_paths | journal_paths
        scanned = deleted = protected = grace_retained = 0
        for object_path in self.objects_root.rglob("*"):
            if not object_path.is_file():
                continue
            scanned += 1
            relative_path = object_path.relative_to(self.data_root).as_posix()
            if relative_path in protected_paths:
                protected += 1
                continue
            if (
                grace_seconds > 0
                and object_path.stat().st_mtime > cutoff_timestamp
            ):
                grace_retained += 1
                continue
            try:
                object_path.unlink()
            except OSError:
                grace_retained += 1
            else:
                deleted += 1
        return OrphanObjectReconciliationResult(
            scanned=scanned,
            deleted=deleted,
            protected=protected,
            grace_retained=grace_retained,
        )

    def collect_garbage(
        self,
        *,
        grace_seconds: int = 3600,
        asset_ids: set[str] | None = None,
        now: datetime | None = None,
        batch_limit: int = ASSET_GC_BATCH_LIMIT,
    ) -> GarbageCollectionResult:
        if grace_seconds < 0:
            raise ValueError("grace_seconds must be nonnegative")
        if batch_limit < 1:
            raise ValueError("asset GC batch limit must be positive")
        current_time = now or _utcnow()
        cutoff = current_time - timedelta(seconds=grace_seconds)
        referenced = self._asset_is_referenced()
        selected = assets.c.id.in_(asset_ids) if asset_ids is not None else True

        # Reference discovery can scan a large asset catalog. Keep that work out
        # of SQLite's single-writer transaction, then recheck only the selected
        # primary keys while holding the write reservation.
        while True:
            with self.engine.connect() as connection:
                reactivated_ids = list(
                    connection.execute(
                        select(assets.c.id)
                        .where(
                            selected,
                            assets.c.gc_marked_at.is_not(None),
                            referenced,
                        )
                        .order_by(assets.c.gc_marked_at, assets.c.id)
                        .limit(batch_limit)
                    ).scalars()
                )
            if not reactivated_ids:
                break
            with immediate_transaction(self.engine) as connection:
                connection.execute(
                    update(assets)
                    .where(
                        assets.c.id.in_(reactivated_ids),
                        assets.c.gc_marked_at.is_not(None),
                        referenced,
                    )
                    .values(gc_marked_at=None, updated_at=current_time)
                )

        with self.engine.connect() as connection:
            candidates = list(
                connection.execute(
                    select(
                        assets.c.id,
                        assets.c.relative_path,
                        assets.c.gc_marked_at,
                    ).where(
                        selected,
                        assets.c.gc_marked_at <= cutoff,
                        ~referenced,
                    )
                    .order_by(assets.c.gc_marked_at, assets.c.id)
                    .limit(batch_limit)
                ).mappings()
            )

        deleted_rows = 0
        deleted_files = 0
        for row in candidates:
            asset_id = str(row["id"])
            path = self.resolve_relative_path(str(row["relative_path"]))
            with immediate_transaction(self.engine) as connection:
                connection.execute(
                    update(assets)
                    .where(
                        assets.c.id == asset_id,
                        assets.c.gc_marked_at.is_not(None),
                        referenced,
                    )
                    .values(gc_marked_at=None, updated_at=current_time)
                )
                still_deletable = connection.execute(
                    select(assets.c.id).where(
                        assets.c.id == asset_id,
                        assets.c.gc_marked_at == row["gc_marked_at"],
                        ~referenced,
                    )
                ).scalar_one_or_none()
                if still_deletable is None:
                    continue
                existed = path.exists()
                try:
                    path.unlink(missing_ok=True)
                except OSError:
                    continue
                deleted = connection.execute(
                    delete(assets).where(
                        assets.c.id == asset_id,
                        assets.c.gc_marked_at == row["gc_marked_at"],
                        ~referenced,
                    )
                )
                if deleted.rowcount == 1:
                    deleted_rows += 1
                    if existed:
                        deleted_files += 1

        with self.engine.connect() as connection:
            unmarked_ids = list(
                connection.execute(
                    select(assets.c.id)
                    .where(
                        selected,
                        assets.c.gc_marked_at.is_(None),
                        ~referenced,
                    )
                    .order_by(assets.c.id)
                    .limit(batch_limit)
                ).scalars()
            )
        marked = 0
        if unmarked_ids:
            with immediate_transaction(self.engine) as connection:
                marked = int(
                    connection.execute(
                        update(assets)
                        .where(
                            assets.c.id.in_(unmarked_ids),
                            selected,
                            assets.c.gc_marked_at.is_(None),
                            ~referenced,
                        )
                        .values(
                            gc_marked_at=current_time,
                            updated_at=current_time,
                        )
                    ).rowcount
                    or 0
                )
        return GarbageCollectionResult(
            marked=marked,
            deleted_rows=deleted_rows,
            deleted_files=deleted_files,
        )

    @staticmethod
    def _asset_is_referenced():
        references = []
        for table in metadata.tables.values():
            if table is assets or table is object_commit_journal:
                continue
            for column in table.columns:
                if any(
                    foreign_key.column.table is assets
                    for foreign_key in column.foreign_keys
                ):
                    references.append(
                        exists(
                            select(1)
                            .select_from(table)
                            .where(column == assets.c.id)
                        )
                    )
        # The frozen inputs include the guide and crops that may since have been replaced.
        inputs = func.json_each(
            continuation_image_versions.c.generation_json, "$.referenceAssetIds"
        ).table_valued("value", joins_implicitly=True)
        saved_inputs = select(inputs.c.value).select_from(continuation_image_versions).where(inputs.c.value.is_not(None))
        return or_(*references, assets.c.id.in_(saved_inputs))
