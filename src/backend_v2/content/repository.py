"""Relational content repository with revision CAS and atomic ordinals."""

from __future__ import annotations

from datetime import timedelta
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
from typing import Any
import uuid

from sqlalchemy import Engine, and_, delete, exists, func, insert, or_, select, update
from sqlalchemy.engine import Connection
from sqlalchemy.exc import IntegrityError
from sqlalchemy.sql import ColumnElement, FromClause

from src.backend_v2.auth.ownership import effective_owner_id
from src.backend_v2.serialization import canonical_json as _json
from src.backend_v2.timestamps import iso_utc, utcnow as _utcnow
from src.backend_v2.content.translation_constraints import (
    empty_translation_constraints,
    validate_translation_constraints,
)
from src.backend_v2.content.page_style import (
    BUBBLE_STYLE_FIELDS,
    automatic_text_direction,
    resolve_bubble_color,
    validate_page_style,
    resolve_new_page_style,
    validate_text_style_defaults,
)
from src.backend_v2.editing.checkpoint import PageCheckpoint
from src.backend_v2.insight.repository import (
    InsightConflict,
    mark_book_insight_derived_stale,
)
from src.backend_v2.jobs.repository import (
    decode_job_progress,
    latest_failed_translation_job_id,
)
from src.backend_v2.settings.online_models import SLOT, is_card_id
from src.backend_v2.settings.validation import model_selections, normalize_model_references, stored_model_selection, validate_setting_payload
from src.backend_v2.storage.assets import AssetRecord, AssetStorageService, is_image_translation_pointer
from src.backend_v2.storage.database import immediate_transaction, read_transaction
from src.backend_v2.storage.defaults import (
    default_translation_settings,
)
from src.backend_v2.storage.schema import (
    ACTIVE_OPERATION_STATUSES,
    ACTIVE_RENDER_REQUEST_STATUSES,
    NONTERMINAL_JOB_STATUSES,
    assets,
    book_tags,
    books,
    bubbles,
    chapter_write_locks,
    chapter_navigation_state,
    chapters,
    continuation_projects,
    idempotency_records,
    fonts,
    job_items,
    jobs,
    operations,
    page_assets,
    page_review_feedback,
    pages,
    render_requests,
    studio_chat_sessions,
    studio_documents,
    tags,
    translation_constraints,
    web_import_drafts,
)
from src.core.bubble_geometry import direction_from_coords
from src.core.config_models import (
    STORED_BUBBLE_FIELDS,
    validate_bubble_payload,
)
from src.shared.translation_settings import merge_settings


_MISSING = object()
_CLIENT_BUBBLE_MUTATION_FIELDS = (
    STORED_BUBBLE_FIELDS - {"autoTextDirection"}
) | {"fontId"}
_CHAPTER_WORK_STATE_KEYS = frozenset(
    {
        "ocrEngine",
        "textDetector",
        "minTextBlockAreaPercent",
        "enableAuxYoloDetection",
        "auxYoloConfThreshold",
        "auxYoloOverlapThreshold",
        "enableSaberYoloRefine",
        "saberYoloRefineOverlapThreshold",
        "baiduOcr",
        "paddleOcrVl",
        "aiVisionOcr",
        "hybridOcr",
        "translation",
        "targetLanguage",
        "translatePrompt",
        "useTextboxPrompt",
        "textboxPrompt",
        "hqTranslation",
        "proofreading",
        "boxExpand",
        "preciseMask",
        "showDetectionDebug",
        "parallel",
        "removeTextWithOcr",
        "lamaDisableResize",
        "lamaRegionalInpainting",
    }
)


def upscale_matches_current_base(upscaled: FromClause) -> ColumnElement[bool]:
    """Standalone upscale results follow the clean asset, or the source when no clean asset exists."""
    base = page_assets.alias("upscale_base")
    current_base_id = (
        select(base.c.asset_id)
        .where(base.c.page_id == upscaled.c.page_id, base.c.role.in_(("clean", "source")))
        .order_by((base.c.role == "clean").desc())
        .limit(1)
        .correlate(upscaled)
        .scalar_subquery()
    )
    return upscaled.c.parent_asset_id == current_base_id


_CHAPTER_MEMORY_FORBIDDEN_KEYS = frozenset(
    {
        "apikey",
        "secretkey",
        "secret",
        "token",
        "password",
        "credentialversionid",
        "textstyle",
        "fontsize",
        "autofontsize",
        "fontfamily",
        "layoutdirection",
        "textcolor",
        "fillcolor",
        "inpaintmethod",
        "useautotextcolor",
        "strokeenabled",
        "strokecolor",
        "strokewidth",
        "linespacing",
        "inlinealign",
        "blockalign",
    }
)


class ContentNotFound(LookupError):
    pass


class ContentConflict(RuntimeError):
    pass


class ContentLocked(RuntimeError):
    def __init__(
        self,
        message: str,
        *,
        details: dict[str, object] | None = None,
    ) -> None:
        super().__init__(message)
        self.details = details


class IdempotencyConflict(ContentConflict):
    pass


def _validate_chapter_settings_memory(payload: dict[str, object]) -> None:
    unknown = sorted(set(payload) - _CHAPTER_WORK_STATE_KEYS)
    if unknown:
        raise ValueError(
            "chapter settings memory contains unsupported fields: "
            + ", ".join(unknown)
        )
    def visit(value: object) -> None:
        if isinstance(value, dict):
            for key, child in value.items():
                normalized = re.sub(r"[^a-z0-9]", "", str(key).casefold())
                if normalized in _CHAPTER_MEMORY_FORBIDDEN_KEYS:
                    raise ValueError(
                        f"chapter settings memory must not contain {key}"
                    )
                visit(child)
        elif isinstance(value, list):
            for child in value:
                visit(child)

    visit(payload)

    validated = validate_setting_payload(
        "translation",
        merge_settings(default_translation_settings(), payload),
    )
    parallel = payload.get("parallel")
    if isinstance(parallel, dict) and "deepLearningLockSize" in parallel:
        parallel["deepLearningLockSize"] = validated["parallel"]["deepLearningLockSize"]


def normalize_logical_path(raw_path: str) -> str:
    normalized = raw_path.replace("\\", "/").strip()
    path = PurePosixPath(normalized)
    if (
        not normalized
        or path.is_absolute()
        or ".." in path.parts
        or any(part in ("", ".") for part in path.parts)
    ):
        raise ValueError("logical source path must be a normalized relative path")
    return path.as_posix()


def deduplicate_logical_path(requested: str, existing: set[str]) -> str:
    if requested not in existing:
        return requested
    path = PurePosixPath(requested)
    suffix = path.suffix
    stem = path.name[: -len(suffix)] if suffix else path.name
    parent = "" if str(path.parent) == "." else f"{path.parent.as_posix()}/"
    counter = 2
    while True:
        candidate = f"{parent}{stem} ({counter}){suffix}"
        if candidate not in existing:
            return candidate
        counter += 1


def natural_sort_key(value: object) -> tuple[object, ...]:
    return tuple(
        int(part) if part.isdigit() else part.casefold()
        for part in re.split(r"(\d+)", str(value))
    )


def continuation_for_chapter(connection: Connection, chapter_id: str):
    """Resolve the linked episode and its unlayered pages for review and chapter export."""
    project = connection.execute(select(continuation_projects).where(
        continuation_projects.c.owner_user_id == effective_owner_id(),
        func.json_extract(continuation_projects.c.payload_json, "$.typesettingChapterId") == chapter_id,
    )).mappings().one_or_none()
    if project is None:
        return None, {}

    from src.backend_v2.insight.continuation_delivery import adopted_pages, typesetting_page_path

    # An embedded version can be active while the editable one is kept for a later switch.
    try:
        embedded = {
            typesetting_page_path(art.ordinal): art
            for art, document in adopted_pages(connection, project)
            if document is None and art.dialogue_layout_json is None
        }
    except InsightConflict as error:
        raise ContentConflict(str(error)) from error
    return {"sourceBookId": project["book_id"], "projectId": project["id"], "episode": project["episode"]}, embedded


class ContentRepository:
    def __init__(self, engine: Engine) -> None:
        self.engine = engine
        database_path = engine.url.database
        self.storage = (
            AssetStorageService(Path(database_path).resolve().parent, engine)
            if database_path and database_path != ":memory:"
            else None
        )

    def list_books(
        self,
        *,
        search: str = "",
        tag_ids: tuple[str, ...] = (),
        sort_by: str = "updated_at",
        sort_order: str = "desc",
    ) -> list[dict[str, object]]:
        if len(tag_ids) != len(set(tag_ids)):
            raise ValueError("tagIds must contain unique IDs")
        if sort_by not in {"title", "created_at", "updated_at"}:
            raise ValueError("sort_by must be title, created_at, or updated_at")
        if sort_order not in {"asc", "desc"}:
            raise ValueError("sort_order must be asc or desc")
        chapter_counts = (
            select(
                chapters.c.book_id,
                func.count(chapters.c.id).label("chapter_count"),
            )
            .group_by(chapters.c.book_id)
            .subquery()
        )
        page_counts = (
            select(
                chapters.c.book_id,
                func.count(pages.c.id).label("page_count"),
            )
            .select_from(chapters.join(pages, pages.c.chapter_id == chapters.c.id))
            .group_by(chapters.c.book_id)
            .subquery()
        )
        statement = (
            select(
                books,
                func.coalesce(chapter_counts.c.chapter_count, 0).label("chapter_count"),
                func.coalesce(page_counts.c.page_count, 0).label("page_count"),
            )
            .outerjoin(chapter_counts, chapter_counts.c.book_id == books.c.id)
            .outerjoin(page_counts, page_counts.c.book_id == books.c.id)
            .where(
                books.c.kind == "library",
                books.c.owner_user_id == effective_owner_id(),
            )
        )
        if sort_by != "title":
            sort_column = (
                books.c.created_at
                if sort_by == "created_at"
                else books.c.updated_at
            )
            statement = statement.order_by(
                sort_column.asc() if sort_order == "asc" else sort_column.desc(),
                books.c.id,
            )
        normalized_search = search.strip()
        if normalized_search:
            pattern = f"%{normalized_search}%"
            statement = statement.where(
                or_(
                    books.c.title.ilike(pattern),
                    books.c.id.in_(
                        select(book_tags.c.book_id)
                        .join(tags, tags.c.id == book_tags.c.tag_id)
                        .where(tags.c.name.ilike(pattern))
                    ),
                )
            )
        if tag_ids:
            statement = statement.where(
                books.c.id.in_(
                    select(book_tags.c.book_id)
                    .where(book_tags.c.tag_id.in_(tag_ids))
                    .group_by(book_tags.c.book_id)
                    .having(func.count(func.distinct(book_tags.c.tag_id)) == len(tag_ids))
                )
            )
        with self.engine.connect() as connection:
            rows = list(connection.execute(statement).mappings())
            tag_rows = list(
                connection.execute(
                    select(book_tags.c.book_id, tags.c.id, tags.c.name, tags.c.color)
                    .join(tags, tags.c.id == book_tags.c.tag_id)
                    .where(book_tags.c.book_id.in_([row["id"] for row in rows]))
                    .order_by(book_tags.c.book_id, tags.c.name, tags.c.id)
                ).mappings()
            ) if rows else []
            job_rows = list(
                connection.execute(
                    select(
                        jobs.c.book_id,
                        jobs.c.status,
                        func.count(jobs.c.id).label("job_count"),
                    )
                    .where(
                        jobs.c.book_id.in_([row["id"] for row in rows]),
                        jobs.c.status.in_(
                            (
                                "queued",
                                "running",
                                "paused",
                                "interrupted",
                                "failed",
                            )
                        ),
                    )
                    .group_by(jobs.c.book_id, jobs.c.status)
                ).mappings()
            ) if rows else []
        if sort_by == "title":
            rows.sort(
                key=lambda row: natural_sort_key(row["title"]),
                reverse=sort_order == "desc",
            )
        tags_by_book: dict[str, list[dict[str, str]]] = {}
        for row in tag_rows:
            tags_by_book.setdefault(str(row["book_id"]), []).append(
                {"id": str(row["id"]), "name": str(row["name"]), "color": str(row["color"])}
            )
        jobs_by_book: dict[str, dict[str, int]] = {}
        for row in job_rows:
            jobs_by_book.setdefault(str(row["book_id"]), {})[
                str(row["status"])
            ] = int(row["job_count"])
        return [
            {
                "id": row["id"],
                "title": row["title"],
                "coverAssetUrl": (
                    f"/api/v2/assets/{row['cover_asset_id']}"
                    if row["cover_asset_id"]
                    else None
                ),
                "chapterCount": row["chapter_count"],
                "pageCount": row["page_count"],
                "tags": tags_by_book.get(str(row["id"]), []),
                "jobStatusSummary": jobs_by_book.get(str(row["id"]), {}),
                "chapterOrderRevision": row["chapter_order_revision"],
                "createdAt": iso_utc(row["created_at"]),
                "updatedAt": iso_utc(row["updated_at"]),
            }
            for row in rows
        ]

    def create_book(
        self,
        *,
        title: str,
        tag_ids: list[str] | None = None,
        cover_asset_id: str | None = None,
    ) -> dict[str, object]:
        with self.engine.begin() as connection:
            book = self.insert_library_book(connection, title=title, cover_asset_id=cover_asset_id)
            if tag_ids is not None:
                self._replace_book_tags(connection, str(book["id"]), tag_ids)
        return book

    @staticmethod
    def insert_library_book(
        connection: Connection, *, title: str, cover_asset_id: str | None = None,
    ) -> dict[str, object]:
        normalized = title.strip()
        if not normalized or len(normalized) > 500:
            raise ValueError("book title must contain 1-500 characters")
        book_id = str(uuid.uuid4())
        connection.execute(
            insert(books).values(
                id=book_id,
                owner_user_id=effective_owner_id(),
                kind="library",
                title=normalized,
                cover_asset_id=cover_asset_id,
            )
        )
        connection.execute(
            insert(translation_constraints).values(
                book_id=book_id,
                payload_json=_json(empty_translation_constraints()),
            )
        )
        return {
            "id": book_id,
            "title": normalized,
            "chapterOrderRevision": 1,
            "coverAssetUrl": (
                f"/api/v2/assets/{cover_asset_id}"
                if cover_asset_id
                else None
            ),
        }

    def get_book(self, book_id: str) -> dict[str, object]:
        with self.engine.connect() as connection:
            book = connection.execute(
                select(books).where(
                    books.c.id == book_id,
                    books.c.kind == "library",
                    books.c.owner_user_id == effective_owner_id(),
                )
            ).mappings().one_or_none()
            if book is None:
                raise ContentNotFound("book not found")
            chapter_rows = list(
                connection.execute(
                    select(
                        chapters.c.id,
                        chapters.c.ordinal,
                        chapters.c.title,
                        chapters.c.page_order_revision,
                        func.count(pages.c.id).label("page_count"),
                    )
                    .outerjoin(pages, pages.c.chapter_id == chapters.c.id)
                    .where(chapters.c.book_id == book_id)
                    .group_by(chapters.c.id)
                    .order_by(chapters.c.ordinal)
                ).mappings()
            )
            tag_rows = list(
                connection.execute(
                    select(tags.c.id, tags.c.name, tags.c.color)
                    .join(book_tags, book_tags.c.tag_id == tags.c.id)
                    .where(book_tags.c.book_id == book_id)
                    .order_by(tags.c.name)
                ).mappings()
            )
            chapter_job_rows = list(
                connection.execute(
                    select(
                        jobs.c.chapter_id,
                        jobs.c.status,
                        func.count(jobs.c.id).label("job_count"),
                    )
                    .where(
                        jobs.c.chapter_id.in_(
                            [row["id"] for row in chapter_rows]
                        ),
                        jobs.c.kind == "translation",
                        jobs.c.status.in_(
                            (
                                "queued",
                                "running",
                                "paused",
                                "interrupted",
                                "failed",
                            )
                        ),
                    )
                    .group_by(jobs.c.chapter_id, jobs.c.status)
                ).mappings()
            ) if chapter_rows else []
        chapter_jobs: dict[str, dict[str, int]] = {}
        for row in chapter_job_rows:
            chapter_jobs.setdefault(str(row["chapter_id"]), {})[
                str(row["status"])
            ] = int(row["job_count"])
        return {
            "id": book["id"],
            "title": book["title"],
            "coverAssetUrl": (
                f"/api/v2/assets/{book['cover_asset_id']}"
                if book["cover_asset_id"]
                else None
            ),
            "chapterOrderRevision": book["chapter_order_revision"],
            "createdAt": iso_utc(book["created_at"]),
            "updatedAt": iso_utc(book["updated_at"]),
            "tags": [dict(row) for row in tag_rows],
            "chapters": [
                {
                    "id": row["id"],
                    "ordinal": row["ordinal"],
                    "title": row["title"],
                    "pageCount": row["page_count"],
                    "pageOrderRevision": row["page_order_revision"],
                    "jobStatusSummary": chapter_jobs.get(str(row["id"]), {}),
                }
                for row in chapter_rows
            ],
        }

    def update_book(
        self,
        *,
        book_id: str,
        title: str | None = None,
        tag_ids: list[str] | None = None,
        cover_asset_id: str | None = None,
        replace_cover: bool = False,
    ) -> dict[str, object]:
        normalized_title: str | None = None
        if title is not None:
            normalized_title = title.strip()
            if not normalized_title or len(normalized_title) > 500:
                raise ValueError("book title must contain 1-500 characters")
        with immediate_transaction(self.engine) as connection:
            values: dict[str, object] = {"updated_at": _utcnow()}
            if normalized_title is not None:
                values["title"] = normalized_title
            if replace_cover:
                values["cover_asset_id"] = cover_asset_id
            changed = connection.execute(
                update(books)
                .where(
                    books.c.id == book_id,
                    books.c.kind == "library",
                    books.c.owner_user_id == effective_owner_id(),
                )
                .values(**values)
            )
            if changed.rowcount != 1:
                raise ContentNotFound("book not found")
            if tag_ids is not None:
                self._replace_book_tags(connection, book_id, tag_ids)
        return self.get_book(book_id)

    def delete_book(self, book_id: str) -> None:
        with immediate_transaction(self.engine) as connection:
            kind = connection.execute(
                select(books.c.kind).where(
                    books.c.id == book_id,
                    books.c.owner_user_id == effective_owner_id(),
                )
            ).scalar_one_or_none()
            if kind != "library":
                raise ContentNotFound("book not found")
            chapter_ids = [
                str(value)
                for value in connection.execute(
                    select(chapters.c.id).where(chapters.c.book_id == book_id)
                ).scalars()
            ]
            self._assert_targets_idle(connection, book_id, chapter_ids)
            connection.execute(
                delete(books).where(
                    books.c.id == book_id,
                    books.c.owner_user_id == effective_owner_id(),
                )
            )

    def batch_delete_books(
        self,
        book_ids: list[str],
    ) -> dict[str, list[dict[str, str]] | list[str]]:
        if not book_ids or len(book_ids) != len(set(book_ids)):
            raise ValueError("bookIds must contain unique IDs")
        deleted: list[str] = []
        rejected: list[dict[str, str]] = []
        for book_id in book_ids:
            try:
                self.delete_book(book_id)
                deleted.append(book_id)
            except (ContentLocked, ContentNotFound) as exc:
                rejected.append(
                    {
                        "bookId": book_id,
                        "reason": (
                            "locked"
                            if isinstance(exc, ContentLocked)
                            else "not_found"
                        ),
                        "message": str(exc),
                    }
                )
        return {"deleted": deleted, "rejected": rejected}

    def update_chapter(self, *, chapter_id: str, title: str) -> dict[str, object]:
        normalized = title.strip()
        if not normalized or len(normalized) > 500:
            raise ValueError("chapter title must contain 1-500 characters")
        with immediate_transaction(self.engine) as connection:
            row = connection.execute(
                select(chapters.c.book_id)
                .join(books, books.c.id == chapters.c.book_id)
                .where(
                    chapters.c.id == chapter_id,
                    books.c.owner_user_id == effective_owner_id(),
                )
            ).mappings().one_or_none()
            if row is None:
                raise ContentNotFound("chapter not found")
            self._assert_targets_idle(
                connection,
                str(row["book_id"]),
                [chapter_id],
            )
            connection.execute(
                update(chapters)
                .where(chapters.c.id == chapter_id)
                .values(title=normalized, updated_at=_utcnow())
            )
        return {"id": chapter_id, "title": normalized}

    def delete_chapter(self, chapter_id: str) -> None:
        with immediate_transaction(self.engine) as connection:
            row = connection.execute(
                select(
                    chapters.c.book_id,
                    chapters.c.ordinal,
                    books.c.kind,
                )
                .join(books, books.c.id == chapters.c.book_id)
                .where(
                    chapters.c.id == chapter_id,
                    books.c.owner_user_id == effective_owner_id(),
                )
            ).mappings().one_or_none()
            if row is None or row["kind"] != "library":
                raise ContentNotFound("chapter not found")
            book_id = str(row["book_id"])
            self._assert_targets_idle(connection, book_id, [chapter_id])
            if connection.execute(
                select(exists().where(pages.c.chapter_id == chapter_id))
            ).scalar_one():
                mark_book_insight_derived_stale(
                    connection,
                    book_id=book_id,
                    now=_utcnow(),
                )
            connection.execute(delete(chapters).where(chapters.c.id == chapter_id))
            following_ids = connection.execute(
                select(chapters.c.id)
                .where(
                    chapters.c.book_id == book_id,
                    chapters.c.ordinal > row["ordinal"],
                )
                .order_by(chapters.c.ordinal)
            ).scalars().all()
            for following_id in following_ids:
                connection.execute(
                    update(chapters)
                    .where(chapters.c.id == following_id)
                    .values(ordinal=chapters.c.ordinal - 1)
                )
            connection.execute(
                update(books)
                .where(books.c.id == book_id)
                .values(
                    chapter_order_revision=books.c.chapter_order_revision + 1,
                    updated_at=_utcnow(),
                )
            )

    def list_tags(self) -> list[dict[str, object]]:
        with self.engine.connect() as connection:
            rows = connection.execute(
                select(
                    tags,
                    func.count(book_tags.c.book_id).label("book_count"),
                )
                .outerjoin(book_tags, book_tags.c.tag_id == tags.c.id)
                .where(tags.c.owner_user_id == effective_owner_id())
                .group_by(tags.c.id)
                .order_by(tags.c.name)
            ).mappings()
            return [
                {
                    "id": row["id"],
                    "name": row["name"],
                    "color": row["color"],
                    "bookCount": row["book_count"],
                }
                for row in rows
            ]

    def create_tag(self, *, name: str, color: str) -> dict[str, object]:
        normalized_name = name.strip()
        normalized_color = self._normalize_color(color)
        if not normalized_name or len(normalized_name) > 200:
            raise ValueError("tag name must contain 1-200 characters")
        tag_id = str(uuid.uuid4())
        try:
            with immediate_transaction(self.engine) as connection:
                connection.execute(
                    insert(tags).values(
                        id=tag_id,
                        owner_user_id=effective_owner_id(),
                        name=normalized_name,
                        color=normalized_color,
                    )
                )
        except IntegrityError as exc:
            raise ContentConflict("tag name already exists") from exc
        return {
            "id": tag_id,
            "name": normalized_name,
            "color": normalized_color,
            "bookCount": 0,
        }

    def update_tag(
        self,
        *,
        tag_id: str,
        name: str,
        color: str,
    ) -> dict[str, object]:
        normalized_name = name.strip()
        normalized_color = self._normalize_color(color)
        if not normalized_name or len(normalized_name) > 200:
            raise ValueError("tag name must contain 1-200 characters")
        try:
            with immediate_transaction(self.engine) as connection:
                changed = connection.execute(
                    update(tags)
                    .where(
                        tags.c.id == tag_id,
                        tags.c.owner_user_id == effective_owner_id(),
                    )
                    .values(
                        name=normalized_name,
                        color=normalized_color,
                        updated_at=_utcnow(),
                    )
                )
                if changed.rowcount != 1:
                    raise ContentNotFound("tag not found")
        except IntegrityError as exc:
            raise ContentConflict("tag name already exists") from exc
        return {
            "id": tag_id,
            "name": normalized_name,
            "color": normalized_color,
        }

    def delete_tag(self, tag_id: str) -> None:
        with immediate_transaction(self.engine) as connection:
            removed = connection.execute(
                delete(tags).where(
                    tags.c.id == tag_id,
                    tags.c.owner_user_id == effective_owner_id(),
                )
            )
            if removed.rowcount != 1:
                raise ContentNotFound("tag not found")

    def batch_update_tags(
        self,
        *,
        book_ids: list[str],
        tag_ids: list[str],
        action: str,
    ) -> None:
        if action not in {"add", "remove"}:
            raise ValueError("tag action must be add or remove")
        if not book_ids or len(book_ids) != len(set(book_ids)):
            raise ValueError("bookIds must contain unique IDs")
        if len(tag_ids) != len(set(tag_ids)):
            raise ValueError("tagIds must contain unique IDs")
        with immediate_transaction(self.engine) as connection:
            existing_books = set(
                connection.execute(
                    select(books.c.id).where(
                        books.c.id.in_(book_ids),
                        books.c.kind == "library",
                        books.c.owner_user_id == effective_owner_id(),
                    )
                ).scalars()
            )
            existing_tags = set(
                connection.execute(
                    select(tags.c.id).where(
                        tags.c.id.in_(tag_ids),
                        tags.c.owner_user_id == effective_owner_id(),
                    )
                ).scalars()
            )
            if existing_books != set(book_ids) or existing_tags != set(tag_ids):
                raise ContentNotFound("book or tag not found")
            if action == "add" and tag_ids:
                connection.execute(
                    insert(book_tags).prefix_with("OR IGNORE"),
                    [
                        {"book_id": book_id, "tag_id": tag_id}
                        for book_id in book_ids
                        for tag_id in tag_ids
                    ],
                )
            elif tag_ids:
                connection.execute(
                    delete(book_tags).where(
                        book_tags.c.book_id.in_(book_ids),
                        book_tags.c.tag_id.in_(tag_ids),
                    )
                )

    def get_constraints(self, book_id: str) -> dict[str, object]:
        with self.engine.connect() as connection:
            row = connection.execute(
                select(translation_constraints).where(
                    translation_constraints.c.book_id == book_id,
                    translation_constraints.c.book_id.in_(
                        select(books.c.id).where(
                            books.c.owner_user_id == effective_owner_id()
                        )
                    ),
                )
            ).mappings().one_or_none()
        if row is None:
            raise ContentNotFound("translation constraints not found")
        return {
            "bookId": book_id,
            "revision": row["revision"],
            "payload": validate_translation_constraints(
                json.loads(row["payload_json"])
            ),
        }

    def update_constraints(
        self,
        *,
        book_id: str,
        base_revision: int,
        payload: dict[str, object],
    ) -> dict[str, object]:
        normalized = validate_translation_constraints(payload)
        with immediate_transaction(self.engine) as connection:
            changed = connection.execute(
                update(translation_constraints)
                .where(
                    translation_constraints.c.book_id == book_id,
                    translation_constraints.c.revision == base_revision,
                    translation_constraints.c.book_id.in_(
                        select(books.c.id).where(
                            books.c.owner_user_id == effective_owner_id()
                        )
                    ),
                )
                .values(
                    payload_json=_json(normalized),
                    revision=base_revision + 1,
                    updated_at=_utcnow(),
                )
            )
            if changed.rowcount != 1:
                exists_book = connection.execute(
                    select(books.c.id).where(
                        books.c.id == book_id,
                        books.c.owner_user_id == effective_owner_id(),
                    )
                ).scalar_one_or_none()
                if exists_book is None:
                    raise ContentNotFound("book not found")
                raise ContentConflict("translation constraints revision changed")
        return {
            "bookId": book_id,
            "revision": base_revision + 1,
            "payload": normalized,
        }

    def quick_workspace_context(self) -> dict[str, str]:
        with self.engine.connect() as connection:
            row = connection.execute(
                select(books.c.id, chapters.c.id.label("chapter_id"))
                .join(chapters, chapters.c.book_id == books.c.id)
                .where(
                    books.c.kind == "quick_workspace",
                    books.c.owner_user_id == effective_owner_id(),
                )
                .order_by(chapters.c.ordinal)
                .limit(1)
            ).mappings().one_or_none()
        if row is None:
            raise ContentNotFound("quick workspace not found")
        return {"bookId": str(row["id"]), "chapterId": str(row["chapter_id"])}

    def translation_bootstrap(
        self,
        *,
        book_id: str | None = None,
        chapter_id: str | None = None,
        page_limit: int | None = None,
    ) -> dict[str, object]:
        if bool(book_id) != bool(chapter_id):
            raise ValueError("bookId and chapterId must be provided together")
        if not book_id:
            context = self.quick_workspace_context()
            book_id = context["bookId"]
            chapter_id = context["chapterId"]
        assert chapter_id is not None
        with self.engine.connect() as connection:
            row = connection.execute(
                select(
                    books.c.id.label("book_id"),
                    books.c.title.label("book_title"),
                    books.c.kind.label("book_kind"),
                    chapters.c.id.label("chapter_id"),
                    chapters.c.title.label("chapter_title"),
                    chapters.c.page_order_revision,
                    chapters.c.settings_memory_json,
                    chapters.c.settings_memory_revision,
                )
                .join(chapters, chapters.c.book_id == books.c.id)
                .where(
                    books.c.id == book_id,
                    chapters.c.id == chapter_id,
                    books.c.owner_user_id == effective_owner_id(),
                )
            ).mappings().one_or_none()
            if row is None:
                raise ContentNotFound("book/chapter translation context not found")
            navigation = connection.execute(
                select(
                    chapter_navigation_state.c.last_visited_page_id,
                    chapter_navigation_state.c.revision,
                ).where(
                    chapter_navigation_state.c.chapter_id == chapter_id
                )
            ).mappings().one_or_none()
            constraints = connection.execute(
                select(
                    translation_constraints.c.payload_json,
                    translation_constraints.c.revision,
                ).where(translation_constraints.c.book_id == book_id)
            ).mappings().one_or_none()
            active_jobs = list(
                connection.execute(
                    select(
                        jobs.c.id,
                        jobs.c.kind,
                        jobs.c.status,
                        jobs.c.queue_rank,
                        jobs.c.latest_progress_json,
                    )
                    .where(
                        jobs.c.chapter_id == chapter_id,
                        jobs.c.status.in_(NONTERMINAL_JOB_STATUSES),
                    )
                    .order_by(jobs.c.queue_rank, jobs.c.created_at)
                ).mappings()
            )
            active_job_ids = [str(job["id"]) for job in active_jobs]
            active_job_pages: dict[str, list[dict[str, str]]] = {
                job_id: [] for job_id in active_job_ids
            }
            if active_job_ids:
                for job_id, page_id, status in connection.execute(
                    select(
                        job_items.c.job_id,
                        job_items.c.page_id,
                        job_items.c.status,
                    )
                    .where(
                        job_items.c.job_id.in_(active_job_ids),
                        job_items.c.page_id.is_not(None),
                    )
                    .order_by(job_items.c.job_id, job_items.c.ordinal)
                ):
                    active_job_pages[str(job_id)].append(
                        {"pageId": str(page_id), "status": str(status)}
                    )
            active_draft = connection.execute(
                select(
                    web_import_drafts.c.id,
                    web_import_drafts.c.status,
                    web_import_drafts.c.revision,
                    web_import_drafts.c.expires_at,
                )
                .where(
                    web_import_drafts.c.chapter_id == chapter_id,
                    web_import_drafts.c.expires_at > _utcnow(),
                    or_(
                        web_import_drafts.c.status == "ready",
                        and_(
                            web_import_drafts.c.status == "extracting",
                            exists(
                                select(jobs.c.id).where(
                                    jobs.c.web_import_draft_id
                                    == web_import_drafts.c.id,
                                    jobs.c.kind == "web_extract",
                                    jobs.c.status.in_(
                                        NONTERMINAL_JOB_STATUSES
                                    ),
                                )
                            ),
                        ),
                        and_(
                            web_import_drafts.c.status == "committing",
                            exists(
                                select(jobs.c.id).where(
                                    jobs.c.web_import_draft_id
                                    == web_import_drafts.c.id,
                                    jobs.c.kind == "web_import_commit",
                                    jobs.c.status.in_(
                                        NONTERMINAL_JOB_STATUSES
                                    ),
                                )
                            ),
                        ),
                    ),
                )
                .order_by(web_import_drafts.c.updated_at.desc())
                .limit(1)
            ).mappings().one_or_none()
        if constraints is None:
            raise ContentNotFound("translation constraints not found")
        settings_memory = json.loads(row["settings_memory_json"])
        if not isinstance(settings_memory, dict):
            raise ValueError("chapter settings memory must be an object")
        _validate_chapter_settings_memory(settings_memory)
        constraint_payload = validate_translation_constraints(
            json.loads(constraints["payload_json"])
        )
        return {
            "book": {
                "id": row["book_id"],
                "title": row["book_title"],
                "kind": row["book_kind"],
            },
            "chapter": {
                "id": row["chapter_id"],
                "title": row["chapter_title"],
                "pageOrderRevision": row["page_order_revision"],
                "settingsMemory": settings_memory,
                "settingsMemoryRevision": row["settings_memory_revision"],
            },
            "pages": self.list_pages(
                chapter_id=chapter_id,
                all_pages=page_limit is None,
                limit=page_limit if page_limit is not None else 50,
            ),
            "navigation": {
                "lastVisitedPageId": (
                    navigation["last_visited_page_id"]
                    if navigation
                    else None
                ),
                "revision": navigation["revision"] if navigation else 0,
            },
            "constraints": {
                "payload": constraint_payload,
                "revision": constraints["revision"],
            },
            "activeJobs": [
                {
                    "id": job["id"],
                    "kind": job["kind"],
                    "status": job["status"],
                    "queueRank": job["queue_rank"],
                    "progress": decode_job_progress(job),
                    "pages": active_job_pages.get(str(job["id"]), []),
                }
                for job in active_jobs
            ],
            "activeWebImportDraft": (
                {
                    "id": active_draft["id"],
                    "status": active_draft["status"],
                    "revision": active_draft["revision"],
                    "expiresAt": active_draft["expires_at"].isoformat(),
                }
                if active_draft
                else None
            ),
        }

    def update_chapter_settings_memory(
        self,
        *,
        chapter_id: str,
        base_revision: int,
        payload: dict[str, object],
    ) -> dict[str, object]:
        from src.backend_v2.storage.platform_repositories import prepare_model_options

        _validate_chapter_settings_memory(payload)
        normalize_model_references("translation", payload)
        for _, selected in model_selections("translation", payload):
            if "provider" in selected:
                selected["provider"] = stored_model_selection(selected["provider"])
            if selected.get("provider") == SLOT or is_card_id(selected.get("provider")):
                for field in ("modelName", "customBaseUrl", "version"):
                    selected.pop(field, None)
        with immediate_transaction(self.engine) as connection:
            changed = connection.execute(
                update(chapters)
                .where(
                    chapters.c.id == chapter_id,
                    chapters.c.settings_memory_revision == base_revision,
                )
                .values(
                    settings_memory_json=_json(payload),
                    settings_memory_revision=base_revision + 1,
                    updated_at=_utcnow(),
                )
            )
            if changed.rowcount != 1:
                if connection.execute(
                    select(chapters.c.id).where(chapters.c.id == chapter_id)
                ).scalar_one_or_none() is None:
                    raise ContentNotFound("chapter not found")
                raise ContentConflict("chapter settings memory revision changed")
            prepare_model_options(connection, "translation", payload)
        return {
            "chapterId": chapter_id,
            "revision": base_revision + 1,
            "payload": payload,
        }

    def update_last_visited_page(
        self,
        *,
        chapter_id: str,
        page_id: str,
    ) -> dict[str, object]:
        with immediate_transaction(self.engine) as connection:
            if connection.execute(
                select(pages.c.id).where(
                    pages.c.id == page_id,
                    pages.c.chapter_id == chapter_id,
                )
            ).scalar_one_or_none() is None:
                raise ContentNotFound("page not found in chapter")
            current = connection.execute(
                select(chapter_navigation_state.c.revision).where(
                    chapter_navigation_state.c.chapter_id == chapter_id
                )
            ).scalar_one_or_none()
            if current is None:
                connection.execute(
                    insert(chapter_navigation_state).values(
                        chapter_id=chapter_id,
                        last_visited_page_id=page_id,
                        revision=1,
                    )
                )
                revision = 1
            else:
                revision = int(current) + 1
                connection.execute(
                    update(chapter_navigation_state)
                    .where(chapter_navigation_state.c.chapter_id == chapter_id)
                    .values(
                        last_visited_page_id=page_id,
                        revision=revision,
                        updated_at=_utcnow(),
                    )
                )
        return {
            "chapterId": chapter_id,
            "lastVisitedPageId": page_id,
            "revision": revision,
        }

    def create_chapter(self, *, book_id: str, title: str) -> dict[str, object]:
        normalized = title.strip()
        if not normalized or len(normalized) > 500:
            raise ValueError("chapter title must contain 1-500 characters")
        chapter_id = str(uuid.uuid4())
        with immediate_transaction(self.engine) as connection:
            book_revision = connection.execute(
                select(books.c.chapter_order_revision).where(
                    books.c.id == book_id,
                    books.c.kind.in_(("library", "quick_workspace")),
                    books.c.owner_user_id == effective_owner_id(),
                )
            ).scalar_one_or_none()
            if book_revision is None:
                raise ContentNotFound("book not found")
            ordinal = (
                connection.execute(
                    select(func.coalesce(func.max(chapters.c.ordinal), 0)).where(
                        chapters.c.book_id == book_id
                    )
                ).scalar_one()
                + 1
            )
            connection.execute(
                insert(chapters).values(
                    id=chapter_id,
                    book_id=book_id,
                    ordinal=ordinal,
                    title=normalized,
                )
            )
            connection.execute(
                update(books)
                .where(
                    books.c.id == book_id,
                    books.c.chapter_order_revision == book_revision,
                )
                .values(
                    chapter_order_revision=book_revision + 1,
                    updated_at=_utcnow(),
                )
            )
        return {
            "id": chapter_id,
            "bookId": book_id,
            "ordinal": ordinal,
            "title": normalized,
            "pageOrderRevision": 1,
        }

    def list_chapters(self, book_id: str) -> dict[str, object]:
        with self.engine.connect() as connection:
            book = connection.execute(
                select(
                    books.c.id,
                    books.c.title,
                    books.c.kind,
                    books.c.chapter_order_revision,
                ).where(
                    books.c.id == book_id,
                    books.c.owner_user_id == effective_owner_id(),
                )
            ).mappings().one_or_none()
            if book is None:
                raise ContentNotFound("book not found")
            rows = list(
                connection.execute(
                    select(
                        chapters.c.id,
                        chapters.c.ordinal,
                        chapters.c.title,
                        chapters.c.page_order_revision,
                        func.count(pages.c.id).label("page_count"),
                    )
                    .outerjoin(pages, pages.c.chapter_id == chapters.c.id)
                    .where(chapters.c.book_id == book_id)
                    .group_by(chapters.c.id)
                    .order_by(chapters.c.ordinal)
                ).mappings()
            )
        return {
            "book": dict(book),
            "chapters": [
                {
                    "id": row["id"],
                    "ordinal": row["ordinal"],
                    "title": row["title"],
                    "pageCount": row["page_count"],
                    "pageOrderRevision": row["page_order_revision"],
                }
                for row in rows
            ],
        }

    def reorder_chapters(
        self,
        *,
        book_id: str,
        ordered_ids: list[str],
        base_revision: int,
    ) -> int:
        with immediate_transaction(self.engine) as connection:
            revision = connection.execute(
                select(books.c.chapter_order_revision).where(
                    books.c.id == book_id,
                    books.c.owner_user_id == effective_owner_id(),
                )
            ).scalar_one_or_none()
            if revision is None:
                raise ContentNotFound("book not found")
            if revision != base_revision:
                raise ContentConflict("chapter order revision changed")
            existing = list(
                connection.execute(
                    select(chapters.c.id)
                    .where(chapters.c.book_id == book_id)
                    .order_by(chapters.c.ordinal)
                ).scalars()
            )
            if len(ordered_ids) != len(set(ordered_ids)) or set(existing) != set(ordered_ids):
                raise ValueError("ordered chapter ids must be an exact permutation")
            offset = len(existing) * 2 + 1
            connection.execute(
                update(chapters)
                .where(chapters.c.book_id == book_id)
                .values(ordinal=chapters.c.ordinal + offset)
            )
            for ordinal, chapter_id in enumerate(ordered_ids, start=1):
                connection.execute(
                    update(chapters)
                    .where(chapters.c.id == chapter_id, chapters.c.book_id == book_id)
                    .values(ordinal=ordinal)
                )
            connection.execute(
                update(books)
                .where(
                    books.c.id == book_id,
                    books.c.chapter_order_revision == base_revision,
                )
                .values(
                    chapter_order_revision=base_revision + 1,
                    updated_at=_utcnow(),
                )
            )
            mark_book_insight_derived_stale(
                connection,
                book_id=book_id,
                now=_utcnow(),
            )
        return base_revision + 1

    def reorder_pages(
        self,
        *,
        chapter_id: str,
        ordered_ids: list[str],
        base_revision: int,
    ) -> int:
        with immediate_transaction(self.engine) as connection:
            chapter = connection.execute(
                select(
                    chapters.c.book_id,
                    chapters.c.page_order_revision,
                ).where(chapters.c.id == chapter_id)
            ).mappings().one_or_none()
            if chapter is None:
                raise ContentNotFound("chapter not found")
            if chapter["page_order_revision"] != base_revision:
                raise ContentConflict("page order revision changed")
            self.assert_chapter_writable(connection, chapter_id)
            existing = list(
                connection.execute(
                    select(pages.c.id)
                    .where(pages.c.chapter_id == chapter_id)
                    .order_by(pages.c.ordinal)
                ).scalars()
            )
            if len(ordered_ids) != len(set(ordered_ids)) or set(existing) != set(
                ordered_ids
            ):
                raise ValueError("ordered page ids must be an exact permutation")
            self.write_page_ordinals(connection, chapter_id, ordered_ids)
            connection.execute(
                update(chapters)
                .where(
                    chapters.c.id == chapter_id,
                    chapters.c.page_order_revision == base_revision,
                )
                .values(
                    page_order_revision=base_revision + 1,
                    updated_at=_utcnow(),
                )
            )
            mark_book_insight_derived_stale(
                connection,
                book_id=str(chapter["book_id"]),
                now=_utcnow(),
            )
        return base_revision + 1

    @staticmethod
    def write_page_ordinals(
        connection: Connection, chapter_id: str, ordered_ids: list[str],
    ) -> None:
        # Vacate the current ordinal range before assigning the new order.
        offset = connection.execute(
            select(func.coalesce(func.max(pages.c.ordinal), 0))
            .where(pages.c.chapter_id == chapter_id)
        ).scalar_one() + 1
        connection.execute(
            update(pages)
            .where(pages.c.chapter_id == chapter_id)
            .values(ordinal=pages.c.ordinal + offset)
        )
        for ordinal, page_id in enumerate(ordered_ids, start=1):
            connection.execute(
                update(pages)
                .where(pages.c.id == page_id, pages.c.chapter_id == chapter_id)
                .values(ordinal=ordinal)
            )

    def delete_page(self, page_id: str) -> None:
        with immediate_transaction(self.engine) as connection:
            page = connection.execute(
                select(
                    pages.c.chapter_id,
                    pages.c.ordinal,
                    chapters.c.book_id,
                )
                .join(chapters, chapters.c.id == pages.c.chapter_id)
                .where(pages.c.id == page_id)
            ).mappings().one_or_none()
            if page is None:
                raise ContentNotFound("page not found")
            chapter_id = str(page["chapter_id"])
            self._assert_targets_idle(
                connection,
                str(page["book_id"]),
                [chapter_id],
            )
            mark_book_insight_derived_stale(
                connection,
                book_id=str(page["book_id"]),
                now=_utcnow(),
            )
            connection.execute(delete(pages).where(pages.c.id == page_id))
            following_ids = connection.execute(
                select(pages.c.id)
                .where(
                    pages.c.chapter_id == chapter_id,
                    pages.c.ordinal > page["ordinal"],
                )
                .order_by(pages.c.ordinal)
            ).scalars().all()
            for following_id in following_ids:
                connection.execute(
                    update(pages)
                    .where(pages.c.id == following_id)
                    .values(ordinal=pages.c.ordinal - 1)
                )
            connection.execute(
                update(chapters)
                .where(chapters.c.id == chapter_id)
                .values(
                    page_order_revision=chapters.c.page_order_revision + 1,
                    updated_at=_utcnow(),
                )
            )

    def clear_chapter_pages(self, chapter_id: str) -> int:
        with immediate_transaction(self.engine) as connection:
            chapter = connection.execute(
                select(chapters.c.book_id).where(chapters.c.id == chapter_id)
            ).mappings().one_or_none()
            if chapter is None:
                raise ContentNotFound("chapter not found")
            self._assert_targets_idle(
                connection,
                str(chapter["book_id"]),
                [chapter_id],
            )
            has_pages = connection.execute(
                select(exists().where(pages.c.chapter_id == chapter_id))
            ).scalar_one()
            if has_pages:
                mark_book_insight_derived_stale(
                    connection,
                    book_id=str(chapter["book_id"]),
                    now=_utcnow(),
                )
            removed = connection.execute(
                delete(pages).where(pages.c.chapter_id == chapter_id)
            )
            deleted_count = int(removed.rowcount or 0)
            if deleted_count:
                connection.execute(
                    update(chapters)
                    .where(chapters.c.id == chapter_id)
                    .values(
                        page_order_revision=chapters.c.page_order_revision + 1,
                        updated_at=_utcnow(),
                    )
                )
            return deleted_count

    def replace_page_source(
        self,
        *,
        page_id: str,
        base_source_revision: int,
        source: AssetRecord,
        thumbnail: AssetRecord,
        idempotency_scope: str,
        idempotency_key: str,
        request_hash: str,
    ) -> tuple[dict[str, object], bool]:
        now = _utcnow()
        with immediate_transaction(self.engine) as connection:
            replay = connection.execute(
                select(
                    idempotency_records.c.request_hash,
                    idempotency_records.c.response_json,
                    idempotency_records.c.expires_at,
                ).where(
                    idempotency_records.c.scope == idempotency_scope,
                    idempotency_records.c.key == idempotency_key,
                    idempotency_records.c.owner_user_id == effective_owner_id(),
                )
            ).mappings().one_or_none()
            if replay is not None:
                if replay["expires_at"] > now:
                    if replay["request_hash"] != request_hash:
                        raise IdempotencyConflict(
                            "Idempotency-Key was reused for different content"
                        )
                    return json.loads(replay["response_json"]), True
                connection.execute(
                    delete(idempotency_records).where(
                        idempotency_records.c.scope == idempotency_scope,
                        idempotency_records.c.key == idempotency_key,
                        idempotency_records.c.owner_user_id == effective_owner_id(),
                    )
                )
            page = connection.execute(
                select(
                    pages.c.chapter_id,
                    pages.c.source_revision,
                    pages.c.document_revision,
                    chapters.c.book_id,
                )
                .join(chapters, chapters.c.id == pages.c.chapter_id)
                .where(pages.c.id == page_id)
            ).mappings().one_or_none()
            if page is None:
                raise ContentNotFound("page not found")
            if page["source_revision"] != base_source_revision:
                raise ContentConflict("page source revision changed")
            self.assert_chapter_writable(
                connection,
                str(page["chapter_id"]),
            )
            self.assert_page_operation_idle(connection, page_id)
            new_source_revision = base_source_revision + 1
            new_document_revision = int(page["document_revision"]) + 1
            connection.execute(delete(bubbles).where(bubbles.c.page_id == page_id))
            connection.execute(
                delete(page_assets).where(
                    page_assets.c.page_id == page_id,
                    page_assets.c.role.not_in(("source", "thumbnail_source")),
                )
            )
            self.bind_replaced_source(
                connection, page_id, new_source_revision, source.id, thumbnail.id,
            )
            connection.execute(
                update(pages)
                .where(
                    pages.c.id == page_id,
                    pages.c.source_revision == base_source_revision,
                )
                .values(
                    source_revision=new_source_revision,
                    document_revision=new_document_revision,
                    rendered_revision=None,
                    render_status="not_rendered",
                    detection_state="unprocessed",
                    is_manually_annotated=False,
                    reading_order_json=None,
                    updated_at=_utcnow(),
                )
            )
            mark_book_insight_derived_stale(
                connection,
                book_id=str(page["book_id"]),
                now=now,
            )
            result = {
                "pageId": page_id,
                "sourceRevision": new_source_revision,
                "documentRevision": new_document_revision,
                "sourceUrl": f"/api/v2/assets/{source.id}",
                "thumbnailSourceUrl": f"/api/v2/assets/{thumbnail.id}",
            }
            connection.execute(
                insert(idempotency_records).values(
                    owner_user_id=effective_owner_id(),
                    scope=idempotency_scope,
                    key=idempotency_key,
                    request_hash=request_hash,
                    http_status=200,
                    response_json=_json(result),
                    resource_type="page",
                    resource_id=page_id,
                    expires_at=now.replace(microsecond=0) + timedelta(days=7),
                )
            )
        return result, False

    @staticmethod
    def assert_page_operation_idle(connection: Connection, page_id: str) -> None:
        if connection.scalar(select(operations.c.id).where(
            operations.c.page_id == page_id,
            operations.c.status.in_(ACTIVE_OPERATION_STATUSES),
        ).limit(1)) is not None:
            raise ContentConflict("page has an active operation")

    @staticmethod
    def bind_replaced_source(
        connection: Connection,
        page_id: str,
        source_revision: int,
        source_asset_id: str,
        thumbnail_asset_id: str,
    ) -> None:
        connection.execute(delete(page_review_feedback).where(page_review_feedback.c.page_id == page_id))
        for role, asset_id, parent in (
            ("source", source_asset_id, None),
            ("thumbnail_source", thumbnail_asset_id, source_asset_id),
        ):
            connection.execute(
                update(page_assets)
                .where(page_assets.c.page_id == page_id, page_assets.c.role == role)
                .values(
                    asset_id=asset_id,
                    input_source_revision=source_revision,
                    input_document_revision=None,
                    parent_asset_id=parent,
                    producer_job_step_id=None,
                    producer_operation_id=None,
                    producer_render_request_id=None,
                )
            )

    @staticmethod
    def insert_source_page(
        connection: Connection,
        *,
        chapter_id: str,
        ordinal: int,
        logical_path: str,
        source_asset_id: str,
        thumbnail_asset_id: str,
        text_style: dict[str, object] | None = None,
    ) -> str:
        page_id = str(uuid.uuid4())
        default_font_id, style_defaults = (
            resolve_new_page_style(connection) if text_style is None
            else validate_text_style_defaults(connection, text_style)
        )
        connection.execute(
            insert(pages).values(
                id=page_id,
                chapter_id=chapter_id,
                ordinal=ordinal,
                logical_source_path=logical_path,
                default_font_id=default_font_id,
                page_style_defaults_json=_json(style_defaults),
            )
        )
        connection.execute(
            insert(page_assets),
            [
                {
                    "page_id": page_id,
                    "role": role,
                    "asset_id": asset_id,
                    "input_source_revision": 1,
                    "parent_asset_id": parent,
                }
                for role, asset_id, parent in (
                    ("source", source_asset_id, None),
                    ("thumbnail_source", thumbnail_asset_id, source_asset_id),
                )
            ],
        )
        return page_id

    def append_page(
        self,
        *,
        chapter_id: str,
        requested_logical_path: str,
        text_style: dict[str, object],
        source: AssetRecord,
        thumbnail: AssetRecord,
        idempotency_scope: str,
        idempotency_key: str,
        request_hash: str,
    ) -> tuple[dict[str, object], bool]:
        logical_path = normalize_logical_path(requested_logical_path)
        now = _utcnow()
        with immediate_transaction(self.engine) as connection:
            replay = connection.execute(
                select(
                    idempotency_records.c.request_hash,
                    idempotency_records.c.http_status,
                    idempotency_records.c.response_json,
                    idempotency_records.c.expires_at,
                ).where(
                    idempotency_records.c.scope == idempotency_scope,
                    idempotency_records.c.key == idempotency_key,
                    idempotency_records.c.owner_user_id == effective_owner_id(),
                )
            ).mappings().one_or_none()
            if replay is not None:
                if replay["expires_at"] > now:
                    if replay["request_hash"] != request_hash:
                        raise IdempotencyConflict(
                            "Idempotency-Key was reused for different content"
                        )
                    return json.loads(replay["response_json"]), True
                connection.execute(
                    delete(idempotency_records).where(
                        idempotency_records.c.scope == idempotency_scope,
                        idempotency_records.c.key == idempotency_key,
                        idempotency_records.c.owner_user_id == effective_owner_id(),
                    )
                )

            chapter = connection.execute(
                select(
                    chapters.c.book_id,
                    chapters.c.page_order_revision,
                ).where(chapters.c.id == chapter_id)
            ).mappings().one_or_none()
            if chapter is None:
                raise ContentNotFound("chapter not found")
            chapter_revision = chapter["page_order_revision"]
            self.assert_chapter_writable(connection, chapter_id)
            existing_pages = list(
                connection.execute(
                    select(pages.c.id, pages.c.logical_source_path, pages.c.ordinal)
                    .where(pages.c.chapter_id == chapter_id)
                    .order_by(pages.c.ordinal)
                ).mappings()
            )
            existing_paths = {row["logical_source_path"] for row in existing_pages}
            final_logical_path = deduplicate_logical_path(logical_path, existing_paths)
            ordinal = existing_pages[-1]["ordinal"] + 1 if existing_pages else 1
            page_id = self.insert_source_page(
                connection,
                chapter_id=chapter_id,
                ordinal=ordinal,
                logical_path=final_logical_path,
                text_style=text_style,
                source_asset_id=source.id,
                thumbnail_asset_id=thumbnail.id,
            )
            imported_order = [row["id"] for row in existing_pages] + [page_id]
            sorted_pages = sorted(
                [*existing_pages, {"id": page_id, "logical_source_path": final_logical_path}],
                key=lambda row: natural_sort_key(row["logical_source_path"]),
            )
            ordered_ids = [row["id"] for row in sorted_pages]
            if ordered_ids != imported_order:
                self.write_page_ordinals(connection, chapter_id, ordered_ids)
                ordinal = ordered_ids.index(page_id) + 1
            connection.execute(
                update(chapters)
                .where(
                    chapters.c.id == chapter_id,
                    chapters.c.page_order_revision == chapter_revision,
                )
                .values(
                    page_order_revision=chapter_revision + 1,
                    updated_at=now,
                )
            )
            mark_book_insight_derived_stale(
                connection,
                book_id=str(chapter["book_id"]),
                now=now,
            )
            response = {
                "page": {
                    "id": page_id,
                    "chapterId": chapter_id,
                    "ordinal": ordinal,
                    "logicalSourcePath": final_logical_path,
                    "sourceRevision": 1,
                    "documentRevision": 1,
                    "width": source.width,
                    "height": source.height,
                    "sourceUrl": f"/api/v2/assets/{source.id}",
                    "thumbnailSourceUrl": f"/api/v2/assets/{thumbnail.id}",
                    "translatedUrl": None,
                },
                "pageOrderRevision": chapter_revision + 1,
            }
            connection.execute(
                insert(idempotency_records).values(
                    owner_user_id=effective_owner_id(),
                    scope=idempotency_scope,
                    key=idempotency_key,
                    request_hash=request_hash,
                    http_status=201,
                    response_json=_json(response),
                    resource_type="page",
                    resource_id=page_id,
                    expires_at=now.replace(microsecond=0) + timedelta(days=7),
                )
            )
        return response, False

    def replay_idempotency(
        self,
        *,
        scope: str,
        key: str,
        request_hash: str,
    ) -> dict[str, object] | None:
        with self.engine.connect() as connection:
            row = connection.execute(
                select(
                    idempotency_records.c.request_hash,
                    idempotency_records.c.response_json,
                ).where(
                    idempotency_records.c.scope == scope,
                    idempotency_records.c.key == key,
                    idempotency_records.c.owner_user_id == effective_owner_id(),
                    idempotency_records.c.expires_at > _utcnow(),
                )
            ).mappings().one_or_none()
        if row is None:
            return None
        if row["request_hash"] != request_hash:
            raise IdempotencyConflict("Idempotency-Key was reused for different content")
        return json.loads(row["response_json"])

    @staticmethod
    def assert_chapter_writable(connection: Connection, chapter_id: str) -> None:
        lock = connection.execute(
            select(chapter_write_locks.c.chapter_id).where(
                chapter_write_locks.c.chapter_id == chapter_id
            )
        ).scalar_one_or_none()
        if lock is not None:
            raise ContentLocked("chapter is reserved by backend work")

    def list_pages(
        self,
        *,
        chapter_id: str,
        after_ordinal: int = 0,
        limit: int = 50,
        all_pages: bool = False,
    ) -> dict[str, object]:
        if limit < 1 or limit > 200:
            raise ValueError("page limit must be between 1 and 200")
        statement = self._page_summary_statement().where(
            pages.c.chapter_id == chapter_id,
            pages.c.ordinal > after_ordinal,
        )
        statement = statement.order_by(pages.c.ordinal)
        if not all_pages:
            statement = statement.limit(limit + 1)
        with self.engine.connect() as connection:
            chapter_revision = connection.execute(
                select(chapters.c.page_order_revision).where(
                    chapters.c.id == chapter_id
                )
            ).scalar_one_or_none()
            if chapter_revision is None:
                raise ContentNotFound("chapter not found")
            rows = list(connection.execute(statement).mappings())
        has_more = not all_pages and len(rows) > limit
        visible = rows[:limit] if has_more else rows
        return {
            "items": [self._page_summary(row) for row in visible],
            "nextCursor": visible[-1]["ordinal"] if has_more and visible else None,
            "pageOrderRevision": chapter_revision,
        }

    def get_chapter_review(self, chapter_id: str, *, ordinals: list[int] | None = None) -> dict[str, object]:
        with read_transaction(self.engine) as connection:
            chapter = connection.execute(
                select(books.c.id.label("bookId"), books.c.title.label("bookTitle"),
                       chapters.c.id.label("chapterId"), chapters.c.title.label("chapterTitle"))
                .join(chapters, chapters.c.book_id == books.c.id)
                .where(chapters.c.id == chapter_id, books.c.owner_user_id == effective_owner_id())
            ).mappings().one_or_none()
            if chapter is None:
                raise ContentNotFound("chapter not found")
            feedback = page_review_feedback.c
            statement = (
                self._page_summary_statement()
                .outerjoin(page_review_feedback, feedback.page_id == pages.c.id)
                .add_columns(feedback.text, feedback.revision, feedback.document_revision.label("reviewed_revision"))
                .where(pages.c.chapter_id == chapter_id)
                .order_by(pages.c.ordinal)
            )
            if ordinals is not None:
                statement = statement.where(pages.c.ordinal.in_(ordinals))
                chapter = {**chapter, "pageCount": connection.scalar(
                    select(func.count()).select_from(pages).where(pages.c.chapter_id == chapter_id)
                )}
            rows = connection.execute(statement).mappings()
            continuation, embedded = continuation_for_chapter(connection, chapter_id)
            items = []
            for row in rows:
                page = self._page_summary(row)
                if art := embedded.get(row["logical_source_path"]):
                    url = f"/api/v2/assets/{art.asset_id}"
                    page.update(sourceUrl=url, translatedUrl=url,
                                thumbnailSourceUrl=f"/api/v2/assets/{art.thumbnail_asset_id}",
                                cleanUrl=None, upscaledUrl=None, isImageTranslation=True, renderStatus="ready",
                                renderedRevision=page["documentRevision"])
                items.append({"page": page, "feedback": {
                    "revision": row["revision"], "documentRevision": row["reviewed_revision"], "text": row["text"],
                } if row["revision"] is not None else None})
            return {**chapter, **({"continuation": continuation} if continuation else {}), "items": items}

    def save_page_review_feedback(
        self, *, page_id: str, document_revision: int, base_revision: int, text: str,
    ) -> dict[str, object]:
        if not isinstance(text, str) or len(text) > 10000:
            raise ValueError("修改意见应为不超过 10000 字的文本")
        feedback = page_review_feedback.c
        with immediate_transaction(self.engine) as connection:
            page = connection.execute(
                select(pages.c.document_revision, feedback.revision, feedback.text,
                       feedback.document_revision.label("reviewed_revision"))
                .join(chapters, chapters.c.id == pages.c.chapter_id)
                .join(books, books.c.id == chapters.c.book_id)
                .outerjoin(page_review_feedback, feedback.page_id == pages.c.id)
                .where(pages.c.id == page_id, books.c.owner_user_id == effective_owner_id())
            ).mappings().one_or_none()
            if page is None:
                raise ContentNotFound("page not found")
            if page["document_revision"] != document_revision:
                raise ContentConflict("页面已有新版，请核对最新译图后再保存意见")
            revision = page["revision"] or 0
            if (page["text"], page["reviewed_revision"]) != (text, document_revision):
                if base_revision != revision:
                    raise ContentConflict("其他窗口已修改此页意见，请核对后再保存")
                revision += 1
                values = dict(text=text, revision=revision, document_revision=document_revision)
                if base_revision:
                    connection.execute(update(page_review_feedback).where(feedback.page_id == page_id).values(**values))
                else:
                    connection.execute(insert(page_review_feedback).values(page_id=page_id, **values))
        return {"text": text, "revision": revision, "documentRevision": document_revision}

    def get_page_summary(self, page_id: str) -> dict[str, object]:
        with self.engine.connect() as connection:
            row = connection.execute(
                self._page_summary_statement().where(pages.c.id == page_id)
            ).mappings().one_or_none()
        if row is None:
            raise ContentNotFound("page not found")
        return self._page_summary(row)

    def get_page_document(self, page_id: str) -> dict[str, object]:
        with read_transaction(self.engine) as connection:
            return self._get_page_document(connection, page_id)

    @staticmethod
    def _editing_state(connection, page_id: str):
        page = connection.execute(select(
            pages.c.chapter_id, pages.c.document_revision, pages.c.rendered_revision, pages.c.render_status,
            pages.c.default_font_id, pages.c.page_style_defaults_json, pages.c.source_revision, pages.c.detection_state,
            select(page_assets.c.asset_id).where(
                page_assets.c.page_id == page_id, page_assets.c.role == "editor_document",
            ).scalar_subquery().label("project_id"),
            exists().where(page_assets.c.page_id == page_id, is_image_translation_pointer(page_assets)).label("flat"),
        ).where(pages.c.id == page_id)).mappings().one_or_none()
        if page is None:
            raise ContentNotFound("page not found")
        return page

    def page_checkpoint(self, connection, page_id: str) -> PageCheckpoint:
        from src.backend_v2.editing.native import NativeEditor

        page = self._editing_state(connection, page_id)
        if page["flat"]:
            raise ValueError("生图翻译成品没有可恢复的分层工程")
        if page["render_status"] in ("awaiting_repair", "repair_failed"):
            raise ContentConflict("请在底图修复完成后备份")
        mask = connection.scalar(select(assets.c.relative_path).join(
            page_assets, page_assets.c.asset_id == assets.c.id,
        ).where(page_assets.c.page_id == page_id, page_assets.c.role == "text_mask"))
        return PageCheckpoint(
            self._get_page_document(connection, page_id), NativeEditor(self.storage).read_document(connection, page_id),
            page["source_revision"], page["detection_state"],
            self.storage.resolve_relative_path(mask).read_bytes() if mask else None,
        )

    def mutate_page_document(
        self,
        *,
        page_id: str,
        base_revision: int,
        mutations: list[dict[str, object]],
        idempotency_key: str,
        default_font_id: object = _MISSING,
        page_style_defaults_patch: dict[str, object] | None = None,
        propagate_style_fields: list[str] | None = None,
        user_mask: bytes | None = None,
        editor_document: bytes | None = None,
        editor_metadata: dict[str, object] | None = None,
        checkpoint: PageCheckpoint | None = None,
        layer_edits: list[dict] | None = None,
        layer_image: bytes | None = None,
        layer_style: dict[str, object] | None = None,
        reading_order: object = _MISSING,
    ) -> tuple[dict[str, object], bool]:
        from src.backend_v2.editing.native import NativeEditor, NATIVE_BUBBLE_FIELDS, time_edit

        if checkpoint is not None:
            editor_document, editor_metadata = checkpoint.project, checkpoint.document
        metadata: dict[str, dict[str, object]] = {}
        if editor_metadata is not None:
            if editor_document is None or editor_metadata.get("pageId") != page_id:
                raise ValueError("撤销快照与当前页面不匹配")
            items = editor_metadata.get("bubbles")
            if not isinstance(items, list):
                raise ValueError("snapshot bubbles must be an array")
            for item in items:
                if not isinstance(item, dict) or not isinstance(item.get("bubbleId"), str):
                    raise ValueError("snapshot bubble identity is invalid")
                bubble_id = item["bubbleId"]
                if bubble_id in metadata:
                    raise ValueError("duplicate snapshot bubble IDs")
                payload = validate_bubble_payload(item.get("payload"), render=False)
                # Native layers own text and style. Only restore the accompanying
                # OCR/detection/repair metadata here, in the same existing commit.
                metadata[bubble_id] = {key: value for key, value in payload.items() if key not in NATIVE_BUBBLE_FIELDS}
            default_font_id = editor_metadata.get("defaultFontId")
            page_style_defaults_patch = editor_metadata.get("pageStyleDefaults")
            reading_order = editor_metadata.get("readingOrder")

        native_edit = editor_document is not None or layer_edits is not None
        if (user_mask is not None or native_edit) and self.storage is None:
            raise ValueError("editing assets are unavailable")
        style_patch = dict(page_style_defaults_patch or {})
        propagation = list(propagate_style_fields or [])
        if layer_style is not None:
            if self.storage is None:
                raise ValueError("editing assets are unavailable")
            if (
                mutations or default_font_id is not _MISSING or style_patch or propagation
                or user_mask is not None or native_edit or reading_order is not _MISSING
            ):
                raise ValueError("layerStyle must be submitted as a separate page mutation")
            if set(layer_style) not in ({"bubbleIds", "presetName"}, {"bubbleIds", "recipe"}):
                raise ValueError("layerStyle requires bubbleIds and either presetName or recipe")
            bubble_ids = layer_style["bubbleIds"]
            if not isinstance(bubble_ids, list) or not bubble_ids or not all(isinstance(item, str) for item in bubble_ids):
                raise ValueError("layerStyle bubbleIds must be a non-empty UUID array")
            for bubble_id in bubble_ids:
                uuid.UUID(bubble_id)
            if len(bubble_ids) != len(set(bubble_ids)):
                raise ValueError("layerStyle bubbleIds must be unique")
            if "recipe" in layer_style:
                from src.backend_v2.editing.style_imitation import validate_style_recipe

                layer_style = {**layer_style, "recipe": validate_style_recipe(layer_style["recipe"])}
            else:
                preset_name = layer_style["presetName"]
                if preset_name is not None and (not isinstance(preset_name, str) or not preset_name.strip()):
                    raise ValueError("layerStyle presetName must be a non-empty string or null")
        order_only = (
            not mutations
            and default_font_id is _MISSING
            and not style_patch
            and not propagation
            and user_mask is None
            and not native_edit
            and layer_style is None
        )
        if order_only and reading_order is _MISSING:
            raise ValueError("page document mutation is empty")
        normalized_mutations: list[dict[str, object]] = []
        for mutation in mutations:
            if not isinstance(mutation, dict):
                raise ValueError("each bubble mutation must be an object")
            normalized = dict(mutation)
            if isinstance(normalized.get("fields"), dict):
                normalized["fields"] = dict(normalized["fields"])  # type: ignore[arg-type]
            normalized_mutations.append(normalized)
        mutations = normalized_mutations
        style_patch = validate_page_style(style_patch, partial=True)
        if len(propagation) != len(set(propagation)):
            raise ValueError("propagateStyleFields must contain unique fields")
        unknown_propagation = set(propagation).difference(BUBBLE_STYLE_FIELDS)
        if unknown_propagation:
            raise ValueError(
                "unknown propagateStyleFields: "
                + ", ".join(sorted(unknown_propagation))
            )
        if "fontFamily" in propagation and default_font_id is _MISSING:
            raise ValueError(
                "fontFamily propagation requires defaultFontId"
            )
        propagated_targets = {BUBBLE_STYLE_FIELDS[field] for field in propagation}
        seen_client_mutation_ids: set[str] = set()
        mutation_keys = {"op", "clientMutationId", "bubbleId", "sourceBubbleId", "fields"}
        for mutation in mutations:
            unknown_keys = set(mutation) - mutation_keys
            if unknown_keys:
                raise ValueError(
                    "unknown bubble mutation fields: "
                    + ", ".join(sorted(unknown_keys))
                )
            operation = mutation.get("op")
            if operation not in {"create", "patch", "delete", "reset"}:
                raise ValueError("bubble mutation op is invalid")
            if "sourceBubbleId" in mutation:
                if operation != "create" or not isinstance(mutation["sourceBubbleId"], str):
                    raise ValueError("sourceBubbleId is only valid for create mutations")
                uuid.UUID(mutation["sourceBubbleId"])
            client_mutation_id = mutation.get("clientMutationId")
            if (
                not isinstance(client_mutation_id, str)
                or not client_mutation_id.strip()
            ):
                raise ValueError("clientMutationId must be a non-empty string")
            if client_mutation_id in seen_client_mutation_ids:
                raise ValueError("clientMutationId must be unique within the batch")
            seen_client_mutation_ids.add(client_mutation_id)
            if operation == "create":
                if "bubbleId" in mutation:
                    raise ValueError("create mutations cannot provide bubbleId")
            else:
                bubble_id = mutation.get("bubbleId")
                if not isinstance(bubble_id, str) or not bubble_id:
                    raise ValueError("bubbleId is required for non-create mutations")
                try:
                    uuid.UUID(bubble_id)
                except ValueError as exc:
                    raise ValueError("bubbleId must be a UUID") from exc
            fields = mutation.get("fields", {})
            if not isinstance(fields, dict):
                raise ValueError("mutation fields must be an object")
            non_payload_fields = {
                "backendBubbleId",
                "bubbleId",
                "clientMutationId",
                "fontFamily",
                "ordinal",
            }.intersection(fields)
            if non_payload_fields:
                raise ValueError(
                    "fields contains non-payload identities: "
                    + ", ".join(sorted(non_payload_fields))
                )
            unknown_fields = set(fields) - _CLIENT_BUBBLE_MUTATION_FIELDS
            if unknown_fields:
                raise ValueError(
                    "unknown bubble fields: "
                    + ", ".join(sorted(unknown_fields))
                )
            if operation == "delete":
                if fields:
                    raise ValueError("delete mutations cannot provide fields")
            else:
                payload_fields = {
                    key: value for key, value in fields.items() if key != "fontId"
                }
                payload_fields = validate_bubble_payload(
                    payload_fields,
                    render=False,
                    partial=True,
                )
                if "coords" in payload_fields:
                    payload_fields["autoTextDirection"] = (
                        direction_from_coords(payload_fields["coords"])
                    )
                if operation != "patch":
                    payload_fields = validate_bubble_payload(
                        payload_fields,
                        render=False,
                    )
                if operation == "patch" and not fields:
                    raise ValueError("patch mutations must provide fields")
                mutation["fields"] = {
                    **payload_fields,
                    **({"fontId": fields["fontId"]} if "fontId" in fields else {}),
                }
            conflicts = (
                propagated_targets.intersection(fields)
                if operation == "patch"
                else set()
            )
            if conflicts:
                raise ValueError(
                    "bubble mutation conflicts with propagated style fields: "
                    + ", ".join(sorted(conflicts))
                )
        request_payload = {
            "baseRevision": base_revision,
            "mutations": mutations,
            "defaultFontId": (
                default_font_id if default_font_id is not _MISSING else "__missing__"
            ),
            "pageStyleDefaultsPatch": style_patch,
            "propagateStyleFields": propagation,
        }
        if editor_document is not None:
            request_payload["editorDocumentChecksum"] = hashlib.sha256(editor_document).hexdigest()
        if layer_edits is not None:
            request_payload["layerEdits"] = layer_edits
        if layer_image is not None:
            request_payload["layerImageChecksum"] = hashlib.sha256(layer_image).hexdigest()
        if editor_metadata is not None:
            request_payload["editorMetadata"] = metadata
        if checkpoint is not None:
            request_payload["checkpoint"] = {
                "sourceRevision": checkpoint.source_revision, "detectionState": checkpoint.detection_state,
                "manual": checkpoint.document["isManuallyAnnotated"],
                "mask": hashlib.sha256(checkpoint.text_mask).hexdigest() if checkpoint.text_mask is not None else None,
            }
        if user_mask is not None:
            request_payload["userMaskChecksum"] = hashlib.sha256(user_mask).hexdigest()
        if layer_style is not None:
            request_payload["layerStyle"] = layer_style
        if reading_order is not _MISSING:
            request_payload["readingOrder"] = reading_order
        request_hash = hashlib.sha256(
            _json(request_payload).encode("utf-8")
        ).hexdigest()
        scope = f"page-document:{page_id}"
        now = _utcnow()

        def replayed(connection):
            replay = connection.execute(
                select(
                    idempotency_records.c.request_hash,
                    idempotency_records.c.response_json,
                ).where(
                    idempotency_records.c.scope == scope,
                    idempotency_records.c.key == idempotency_key,
                    idempotency_records.c.owner_user_id == effective_owner_id(),
                    idempotency_records.c.expires_at > now,
                )
            ).mappings().one_or_none()
            if replay is not None:
                if replay["request_hash"] != request_hash:
                    raise IdempotencyConflict(
                        "Idempotency-Key was reused for a different page mutation"
                    )
                return json.loads(replay["response_json"])
            return None

        def checked_page(connection):
            page = self._editing_state(connection, page_id)
            if page["document_revision"] != base_revision:
                raise ContentConflict("page document revision changed")
            if checkpoint is not None and checkpoint.source_revision != page["source_revision"]:
                raise ContentConflict("备份与当前原图版本不匹配")
            if native_edit and page["flat"]:
                raise ValueError("生图翻译成品是整张图片，不能作为可编辑图层操作")
            if native_edit and page["render_status"] == "awaiting_repair":
                raise ContentConflict("请等待底图修复完成")
            if layer_edits is not None and page["render_status"] == "repair_failed":
                raise ContentConflict("底图修复失败，请先重试修复或恢复页面备份")
            self.assert_chapter_writable(connection, str(page["chapter_id"]))
            self.assert_page_operation_idle(connection, page_id)
            return page

        # Decode/update the native project under a read snapshot, without reserving the writer.
        with time_edit("prepare", page_id, base_revision), read_transaction(self.engine) as connection:
            replay = replayed(connection)
            if replay is not None:
                return replay, True
            page = checked_page(connection)
            existing_rows = list(
                connection.execute(
                    select(
                        bubbles.c.id,
                        bubbles.c.ordinal,
                        bubbles.c.font_id,
                        bubbles.c.payload_json,
                    )
                    .where(bubbles.c.page_id == page_id)
                    .order_by(bubbles.c.ordinal)
                ).mappings()
            )
            documents: dict[str, dict[str, object]] = {
                str(row["id"]): {
                    "bubbleId": str(row["id"]),
                    "fontId": row["font_id"],
                    "payload": validate_bubble_payload(
                        json.loads(row["payload_json"]),
                        render=False,
                    ),
                }
                for row in existing_rows
            }
            order = [str(row["id"]) for row in existing_rows]
            mutation_results: list[dict[str, str]] = []
            native_fields: dict[str, set[str]] = {bubble_id: set() for bubble_id in documents}
            renderable_change = False
            validated_font_ids: set[str] = set()

            def validate_font_reference(value: object, *, field: str) -> None:
                if value is None:
                    return
                if not isinstance(value, str) or not value:
                    raise ValueError(f"{field} must be a non-empty string or null")
                if value in validated_font_ids:
                    return
                if connection.execute(
                    select(fonts.c.id).where(
                        fonts.c.id == value,
                        or_(
                            fonts.c.owner_user_id.is_(None),
                            fonts.c.owner_user_id == effective_owner_id(),
                        ),
                    )
                ).scalar_one_or_none() is None:
                    raise ContentNotFound("font not found")
                validated_font_ids.add(value)

            if default_font_id is not _MISSING:
                validate_font_reference(default_font_id, field="defaultFontId")
            current_style = validate_page_style(
                json.loads(page["page_style_defaults_json"]),
                partial=False,
            )
            if style_patch:
                current_style.update(style_patch)
            auto_fit_ids = []
            native_editor = None
            native_result = None
            if native_edit:
                native_editor = NativeEditor(self.storage)
                native_result = native_editor.prepare(connection, page_id, uploaded=editor_document,
                                                      layer_edits=layer_edits, layer_image=layer_image)
                if checkpoint is not None:
                    checkpoint.validate_mask((native_result.width, native_result.height))
                projected = native_result.bubbles
                ids = [str(item["bubbleId"]) for item in projected]
                if len(ids) != len(set(ids)):
                    raise ValueError("duplicate native text IDs")
                for item in projected:
                    uuid.UUID(str(item["bubbleId"]))
                    validate_font_reference(item["fontId"], field="fontId")
                if ids and connection.execute(select(bubbles.c.id).where(
                    bubbles.c.id.in_(ids), bubbles.c.page_id != page_id,
                )).first() is not None:
                    raise ValueError("native text ID belongs to another page")
                order = ids
                documents = {item["bubbleId"]: item for item in projected}
                if editor_metadata is not None:
                    if set(metadata) != set(ids):
                        raise ValueError("撤销快照的文本框与工程不匹配")
                    for item in projected:
                        item["payload"].update(metadata[item["bubbleId"]])
                renderable_change = True
            source_bubble_ids = set(documents)
            for mutation in mutations:
                operation = str(mutation["op"])
                client_mutation_id = str(mutation["clientMutationId"])
                fields = mutation.get("fields", {})
                if operation == "create":
                    source_id = mutation.get("sourceBubbleId")
                    if source_id is not None and source_id not in source_bubble_ids:
                        raise ContentNotFound("source text layer not found on this page")
                    bubble_id = str(uuid.uuid4())
                    validate_font_reference(fields.get("fontId"), field="fontId")
                    documents[bubble_id] = {
                        "bubbleId": bubble_id,
                        **({"sourceBubbleId": source_id} if source_id is not None else {}),
                        "fontId": fields.get("fontId"),
                        "payload": {
                            key: value
                            for key, value in fields.items()
                            if key != "fontId"
                        },
                    }
                    order.append(bubble_id)
                    mutation_results.append(
                        {
                            "op": operation,
                            "clientMutationId": client_mutation_id,
                            "bubbleId": bubble_id,
                        }
                    )
                    renderable_change = True
                    continue
                bubble_id = str(mutation["bubbleId"])
                if bubble_id not in documents:
                    raise ContentNotFound(f"bubble {bubble_id} not found")
                if operation == "delete":
                    documents.pop(bubble_id)
                    order.remove(bubble_id)
                    mutation_results.append(
                        {
                            "op": operation,
                            "clientMutationId": client_mutation_id,
                            "bubbleId": bubble_id,
                        }
                    )
                    renderable_change = True
                    continue
                current = documents[bubble_id]
                before_font_id = current["fontId"]
                before_payload = dict(current["payload"])  # type: ignore[arg-type]
                if "fontId" in fields:
                    validate_font_reference(fields["fontId"], field="fontId")
                    current["fontId"] = fields["fontId"]
                payload_fields = {
                    key: value
                    for key, value in fields.items()
                    if key != "fontId"
                }
                if operation == "patch":
                    native_fields.setdefault(bubble_id, set()).update(fields)
                    renderable_change = renderable_change or bool(set(fields).intersection(NATIVE_BUBBLE_FIELDS | {"fontId"}))
                if operation == "reset":
                    current["payload"] = payload_fields
                    current["replace"] = True
                else:
                    current_payload = dict(before_payload)
                    current_payload.update(payload_fields)
                    current["payload"] = current_payload
                renderable_change = renderable_change or (
                    current["fontId"] != before_font_id
                    or self._render_payload_changed(
                        before_payload,
                        dict(current["payload"]),  # type: ignore[arg-type]
                    )
                )
                mutation_results.append(
                    {
                        "op": operation,
                        "clientMutationId": client_mutation_id,
                        "bubbleId": bubble_id,
                    }
                )

            if propagation:
                propagation_order = [field for field in BUBBLE_STYLE_FIELDS if field in propagation]
                for document in documents.values():
                    payload = dict(document["payload"])  # type: ignore[arg-type]
                    requested = set(propagated_targets)
                    for field in propagation_order:
                        if field == "fontFamily":
                            document["fontId"] = default_font_id
                        elif field == "layoutDirection":
                            value = current_style[field]
                            payload["textDirection"] = (
                                automatic_text_direction(payload)
                                if value == "auto"
                                else value
                            )
                        elif field in {"textColor", "fillColor"}:
                            color = resolve_bubble_color(payload, current_style, field)
                            if color is None:
                                requested.discard(field)
                            else:
                                payload[field] = color
                        elif field == "fontSize" and current_style["autoFontSize"]:
                            if payload["translatedText"].strip():
                                auto_fit_ids.append(document["bubbleId"])
                        else:
                            payload[field] = current_style[field]
                    if document["bubbleId"] in native_fields:
                        native_fields[document["bubbleId"]].update(requested)
                    renderable_change = renderable_change or bool(requested.intersection(NATIVE_BUBBLE_FIELDS | {"fontId"}))
                    document["payload"] = payload

            if auto_fit_ids:
                if self.storage is None:
                    raise ValueError("editing assets are unavailable")
                default_id = default_font_id if default_font_id is not _MISSING else page["default_font_id"]
                fitted = NativeEditor(self.storage).fit_text(connection, page_id, auto_fit_ids,
                    documents=[{**document, "fontId": document["fontId"] or default_id} for document in documents.values()],
                    fields=native_fields)
                for item in fitted:
                    bubble_id, calculated = item["bubbleId"], item["fontSize"]
                    renderable_change |= documents[bubble_id]["payload"]["fontSize"] != calculated
                    documents[bubble_id]["payload"]["fontSize"] = calculated

            for document in documents.values():
                document["payload"] = validate_bubble_payload(
                    document["payload"],
                    render=False,
                )

            new_revision = base_revision + 1
            if layer_style is not None and not set(layer_style["bubbleIds"]).issubset(documents):
                raise ContentNotFound("text layer not found on this page")
            renderable_change |= layer_style is not None
            if self.storage is not None and not native_edit and (renderable_change or user_mask is not None):
                native_editor = NativeEditor(self.storage)
                native_result = native_editor.prepare(
                    connection, page_id,
                    documents=[documents[id] for id in order] if layer_style is None else None,
                    mask_override=user_mask, fields=native_fields, layer_style=layer_style,
                )
                documents = {item["bubbleId"]: item for item in native_result.bubbles}
            if reading_order is not _MISSING and reading_order is not None:
                if (
                    not isinstance(reading_order, list)
                    or not all(isinstance(bubble_id, str) for bubble_id in reading_order)
                    or len(reading_order) != len(documents)
                    or set(reading_order) != documents.keys()
                ):
                    raise ValueError("阅读顺序必须包含本页每个文本框一次")
        # Publish through the same command transaction after checking its original revision again.
        with time_edit("commit", page_id, base_revision), immediate_transaction(self.engine) as connection:
            replay = replayed(connection)
            if replay is not None:
                return replay, True
            # A remove-text job may have replaced the background without changing the
            # bubble revision while the editor was preparing this batch.
            prepared = page
            page = checked_page(connection)
            if page["project_id"] != prepared["project_id"] or page["source_revision"] != prepared["source_revision"]:
                raise ContentConflict("编辑工程已更新，请重新读取页面")
            has_current_translated = (
                connection.execute(
                    select(page_assets.c.asset_id).where(
                        page_assets.c.page_id == page_id,
                        page_assets.c.role == "translated",
                    )
                ).scalar_one_or_none()
                is not None
            )
            has_active_render = (
                connection.execute(
                    select(render_requests.c.id).where(
                        render_requests.c.page_id == page_id,
                        render_requests.c.status.in_(
                            ACTIVE_RENDER_REQUEST_STATUSES
                        ),
                    )
                ).scalar_one_or_none()
                is not None
            )
            if native_editor is not None and native_result is not None:
                native_editor.publish(connection, page_id, new_revision, native_result, checkpoint=checkpoint)
            elif reading_order is not _MISSING and not mutations and not propagation:
                connection.execute(
                    update(bubbles)
                    .where(bubbles.c.page_id == page_id)
                    .values(updated_revision=new_revision)
                )
            else:
                NativeEditor._publish_bubbles(connection, page_id, new_revision, [documents[id] for id in order])
            has_drawable_text = any(
                document["payload"]["translatedText"].strip()
                for document in documents.values()
            )
            needs_render = renderable_change and (
                has_current_translated or has_drawable_text or native_edit
            )
            repair_blocks_render = checkpoint is None and page["render_status"] in {
                "awaiting_repair",
                "repair_failed",
            }
            advance_render_request = not repair_blocks_render and (
                needs_render or has_active_render
            )
            page_values: dict[str, object] = {
                "document_revision": new_revision,
                "updated_at": _utcnow(),
            }
            if checkpoint is not None:
                page_values["detection_state"] = checkpoint.detection_state
                page_values["is_manually_annotated"] = checkpoint.document["isManuallyAnnotated"]
            elif not order_only:
                page_values["is_manually_annotated"] = True
                if mutations:
                    page_values["detection_state"] = "processed"
            if default_font_id is not _MISSING:
                page_values["default_font_id"] = default_font_id
            if style_patch:
                page_values["page_style_defaults_json"] = _json(current_style)
            if reading_order is not _MISSING:
                page_values["reading_order_json"] = (
                    None if reading_order is None else _json(reading_order)
                )
                if native_result is None and not renderable_change:
                    connection.execute(
                        update(page_assets)
                        .where(
                            page_assets.c.page_id == page_id,
                            page_assets.c.role.in_(("clean", "editor_document")),
                            page_assets.c.input_document_revision == base_revision,
                        )
                        .values(input_document_revision=new_revision)
                    )
            if advance_render_request:
                page_values["render_status"] = "stale"
            elif (
                page["render_status"] == "ready"
                and page["rendered_revision"] == base_revision
            ):
                page_values["rendered_revision"] = new_revision
                connection.execute(
                    update(page_assets)
                    .where(
                        page_assets.c.page_id == page_id,
                        page_assets.c.role == "translated",
                        page_assets.c.input_document_revision == base_revision,
                    )
                    .values(input_document_revision=new_revision)
                )
            changed = connection.execute(
                update(pages)
                .where(
                    pages.c.id == page_id,
                    pages.c.document_revision == base_revision,
                )
                .values(**page_values)
            )
            if changed.rowcount != 1:
                raise ContentConflict("page document revision changed")
            if advance_render_request:
                from src.backend_v2.operations.repository import (
                    RenderRequestRepository,
                )

                RenderRequestRepository(self.engine).upsert(
                    connection,
                    page_id=page_id,
                    requested_revision=new_revision,
                )
            result = {
                "document": self._get_page_document(connection, page_id),
                "mutationResults": mutation_results,
            }
            connection.execute(
                insert(idempotency_records).values(
                    owner_user_id=effective_owner_id(),
                    scope=scope,
                    key=idempotency_key,
                    request_hash=request_hash,
                    http_status=200,
                    response_json=_json(result),
                    resource_type="page_document",
                    resource_id=page_id,
                    expires_at=now + timedelta(hours=24),
                )
            )
        return result, False

    @staticmethod
    def _page_document_revision(connection: Any, page_id: str) -> int:
        revision = connection.execute(
            select(pages.c.document_revision).where(pages.c.id == page_id)
        ).scalar_one_or_none()
        if revision is None:
            raise ContentNotFound("page not found")
        return revision

    @staticmethod
    def _get_page_document(
        connection: Any,
        page_id: str,
    ) -> dict[str, object]:
        page = connection.execute(
            select(
                pages.c.id,
                pages.c.chapter_id,
                pages.c.document_revision,
                pages.c.render_status,
                pages.c.default_font_id,
                pages.c.page_style_defaults_json,
                pages.c.is_manually_annotated,
                pages.c.reading_order_json,
            ).where(pages.c.id == page_id)
        ).mappings().one_or_none()
        if page is None:
            raise ContentNotFound("page not found")
        page_style = validate_page_style(
            json.loads(page["page_style_defaults_json"]),
            partial=False,
        )
        bubble_rows = list(
            connection.execute(
                select(
                    bubbles.c.id,
                    bubbles.c.ordinal,
                    bubbles.c.font_id,
                    bubbles.c.payload_json,
                    bubbles.c.updated_revision,
                )
                .where(bubbles.c.page_id == page_id)
                .order_by(bubbles.c.ordinal)
            ).mappings()
        )
        bubble_documents: list[dict[str, object]] = []
        for row in bubble_rows:
            payload = validate_bubble_payload(
                json.loads(row["payload_json"]),
                render=False,
            )
            bubble_documents.append(
                {
                    "bubbleId": row["id"],
                    "ordinal": row["ordinal"],
                    "fontId": row["font_id"],
                    "payload": payload,
                    "updatedRevision": row["updated_revision"],
                }
            )
        document = {
            "pageId": page["id"],
            "chapterId": page["chapter_id"],
            "documentRevision": page["document_revision"],
            "renderStatus": page["render_status"],
            "defaultFontId": page["default_font_id"],
            "pageStyleDefaults": page_style,
            "isManuallyAnnotated": bool(page["is_manually_annotated"]),
            "bubbles": bubble_documents,
        }
        if page["reading_order_json"] is not None:
            document["readingOrder"] = json.loads(page["reading_order_json"])
        return document

    @staticmethod
    def _render_payload_changed(
        before: dict[str, object],
        after: dict[str, object],
    ) -> bool:
        from src.backend_v2.editing.native import NATIVE_BUBBLE_FIELDS

        return any(
            before.get(field) != after.get(field)
            for field in NATIVE_BUBBLE_FIELDS
        )

    @staticmethod
    def _page_summary_statement():
        asset_aliases = {
            role: page_assets.alias(name=f"pa_{role}")
            for role in (
                "source",
                "thumbnail_source",
                "clean",
                "upscaled",
                "translated",
            )
        }
        statement = select(
            pages,
            *[
                alias.c.asset_id.label(f"{role}_asset_id")
                for role, alias in asset_aliases.items()
            ],
            assets.c.width.label("source_width"),
            assets.c.height.label("source_height"),
            is_image_translation_pointer(asset_aliases["translated"]).label("is_image_translation"),
            latest_failed_translation_job_id().label("failed_translation_job_id"),
        )
        for role, alias in asset_aliases.items():
            on_clause = and_(alias.c.page_id == pages.c.id, alias.c.role == role)
            if role == "upscaled":
                on_clause = and_(on_clause, upscale_matches_current_base(alias))
            statement = statement.outerjoin(alias, on_clause)
        return statement.outerjoin(
            assets,
            assets.c.id == asset_aliases["source"].c.asset_id,
        )

    @staticmethod
    def _page_summary(row: dict[str, Any]) -> dict[str, object]:
        def url(role: str) -> str | None:
            asset_id = row.get(f"{role}_asset_id")
            return f"/api/v2/assets/{asset_id}" if asset_id else None

        failure_job_id = row.get("failed_translation_job_id")
        return {
            "id": row["id"],
            "chapterId": row["chapter_id"],
            "ordinal": row["ordinal"],
            "logicalSourcePath": row["logical_source_path"],
            "width": row.get("source_width"),
            "height": row.get("source_height"),
            "sourceRevision": row["source_revision"],
            "documentRevision": row["document_revision"],
            "renderedRevision": row["rendered_revision"],
            "renderStatus": row["render_status"],
            "detectionState": row["detection_state"],
            "isManuallyAnnotated": bool(row["is_manually_annotated"]),
            "sourceUrl": url("source"),
            "thumbnailSourceUrl": url("thumbnail_source"),
            "cleanUrl": url("clean"),
            "upscaledUrl": url("upscaled"),
            "translatedUrl": url("translated"),
            **({"isImageTranslation": True} if row.get("is_image_translation") else {}),
            **({"failedTranslationJobId": failure_job_id} if failure_job_id else {}),
        }

    def reset_quick_workspace(self) -> dict[str, str]:
        with immediate_transaction(self.engine) as connection:
            book = connection.execute(
                select(books.c.id).where(
                    books.c.kind == "quick_workspace",
                    books.c.owner_user_id == effective_owner_id(),
                )
            ).scalar_one_or_none()
            if book is None:
                book = str(uuid.uuid4())
                connection.execute(
                    insert(books).values(
                        id=book,
                        owner_user_id=effective_owner_id(),
                        kind="quick_workspace",
                        title="快速翻译",
                    )
                )
            chapter_ids = list(
                connection.execute(
                    select(chapters.c.id).where(chapters.c.book_id == book)
                ).scalars()
            )
            self._assert_targets_idle(connection, book, chapter_ids)
            connection.execute(delete(chapters).where(chapters.c.book_id == book))
            connection.execute(
                delete(translation_constraints).where(
                    translation_constraints.c.book_id == book
                )
            )
            chapter_id = str(uuid.uuid4())
            connection.execute(
                insert(chapters).values(
                    id=chapter_id,
                    book_id=book,
                    ordinal=1,
                    title="快速翻译",
                )
            )
            connection.execute(
                insert(translation_constraints).values(
                    book_id=book,
                    payload_json=_json(empty_translation_constraints()),
                )
            )
            connection.execute(
                update(books)
                .where(books.c.id == book)
                .values(
                    chapter_order_revision=books.c.chapter_order_revision + 1,
                    updated_at=_utcnow(),
                )
            )
        return {"bookId": str(book), "chapterId": chapter_id}

    def promote_quick_workspace(
        self,
        *,
        chapter_title: str,
        new_book_title: str | None = None,
        target_book_id: str | None = None,
    ) -> dict[str, str]:
        normalized_chapter_title = chapter_title.strip()
        if not normalized_chapter_title or len(normalized_chapter_title) > 500:
            raise ValueError("chapter title must contain 1-500 characters")
        if (new_book_title is None) == (target_book_id is None):
            raise ValueError("choose exactly one target: new book or existing book")
        normalized_new_book_title: str | None = None
        normalized_target_book_id: str | None = None
        if new_book_title is not None:
            normalized_new_book_title = new_book_title.strip()
            if not normalized_new_book_title or len(normalized_new_book_title) > 500:
                raise ValueError("new book title must contain 1-500 characters")
        else:
            assert target_book_id is not None
            normalized_target_book_id = target_book_id.strip()
            if not normalized_target_book_id:
                raise ValueError("target book ID is required")
        with immediate_transaction(self.engine) as connection:
            quick_book_id = connection.execute(
                select(books.c.id).where(
                    books.c.kind == "quick_workspace",
                    books.c.owner_user_id == effective_owner_id(),
                )
            ).scalar_one_or_none()
            if quick_book_id is None:
                raise ContentNotFound("quick workspace not found")
            quick_chapters = list(
                connection.execute(
                    select(chapters.c.id)
                    .where(chapters.c.book_id == quick_book_id)
                    .order_by(chapters.c.ordinal)
                ).scalars()
            )
            if len(quick_chapters) != 1:
                raise ContentConflict("quick workspace must contain exactly one chapter")
            source_chapter_id = str(quick_chapters[0])
            self._assert_targets_idle(
                connection,
                str(quick_book_id),
                [source_chapter_id],
            )

            if normalized_new_book_title is not None:
                duplicate_book = connection.execute(
                    select(books.c.id).where(
                        books.c.kind == "library",
                        books.c.owner_user_id == effective_owner_id(),
                        func.lower(books.c.title)
                        == normalized_new_book_title.lower(),
                    )
                ).scalar_one_or_none()
                if duplicate_book is not None:
                    raise ValueError("new book title already exists")
                destination_book_id = str(uuid.uuid4())
                connection.execute(
                    insert(books).values(
                        id=destination_book_id,
                        owner_user_id=effective_owner_id(),
                        kind="library",
                        title=normalized_new_book_title,
                    )
                )
                source_constraints = connection.execute(
                    select(
                        translation_constraints.c.payload_json,
                    ).where(
                        translation_constraints.c.book_id == quick_book_id
                    )
                ).mappings().one_or_none()
                if source_constraints is None:
                    raise ContentNotFound("translation constraints not found")
                source_constraint_payload = validate_translation_constraints(
                    json.loads(source_constraints["payload_json"])
                )
                connection.execute(
                    insert(translation_constraints).values(
                        book_id=destination_book_id,
                        payload_json=_json(source_constraint_payload),
                    )
                )
            else:
                assert normalized_target_book_id is not None
                destination_book_id = normalized_target_book_id
                destination = connection.execute(
                    select(books.c.kind)
                    .join(
                        translation_constraints,
                        translation_constraints.c.book_id == books.c.id,
                    )
                    .where(
                        books.c.id == destination_book_id,
                        books.c.owner_user_id == effective_owner_id(),
                    )
                ).mappings().one_or_none()
                if destination is None or destination["kind"] != "library":
                    raise ContentNotFound("target library book not found")
                duplicate_chapter = connection.execute(
                    select(chapters.c.id).where(
                        chapters.c.book_id == destination_book_id,
                        func.lower(chapters.c.title)
                        == normalized_chapter_title.lower(),
                    )
                ).scalar_one_or_none()
                if duplicate_chapter is not None:
                    raise ValueError("chapter title already exists in target book")

            destination_ordinal = (
                connection.execute(
                    select(func.coalesce(func.max(chapters.c.ordinal), 0)).where(
                        chapters.c.book_id == destination_book_id
                    )
                ).scalar_one()
                + 1
            )
            connection.execute(
                update(chapters)
                .where(chapters.c.id == source_chapter_id)
                .values(
                    book_id=destination_book_id,
                    ordinal=destination_ordinal,
                    title=normalized_chapter_title,
                    updated_at=_utcnow(),
                )
            )
            connection.execute(
                update(books)
                .where(books.c.id == destination_book_id)
                .values(
                    chapter_order_revision=books.c.chapter_order_revision + 1,
                    updated_at=_utcnow(),
                )
            )
            connection.execute(
                delete(translation_constraints).where(
                    translation_constraints.c.book_id == quick_book_id
                )
            )
            connection.execute(
                insert(translation_constraints).values(
                    book_id=quick_book_id,
                    payload_json=_json(empty_translation_constraints()),
                )
            )
            new_quick_chapter_id = str(uuid.uuid4())
            connection.execute(
                insert(chapters).values(
                    id=new_quick_chapter_id,
                    book_id=quick_book_id,
                    ordinal=1,
                    title="快速翻译",
                )
            )
            connection.execute(
                update(books)
                .where(books.c.id == quick_book_id)
                .values(
                    chapter_order_revision=books.c.chapter_order_revision + 1,
                    updated_at=_utcnow(),
                )
            )
        return {
            "bookId": destination_book_id,
            "chapterId": source_chapter_id,
            "quickChapterId": new_quick_chapter_id,
        }

    @staticmethod
    def _assert_targets_idle(
        connection: object,
        book_id: str,
        chapter_ids: list[str],
    ) -> None:
        session_document = studio_documents.alias(
            "content_guard_session_document"
        )
        active_jobs = list(
            connection.execute(  # type: ignore[attr-defined]
                select(jobs.c.id, jobs.c.status).where(
                    jobs.c.status.in_(NONTERMINAL_JOB_STATUSES),
                    or_(
                        jobs.c.book_id == book_id,
                        jobs.c.chapter_id.in_(chapter_ids) if chapter_ids else False,
                    ),
                )
            ).mappings()
        )
        active_operation_ids = [
            str(value)
            for value in connection.execute(  # type: ignore[attr-defined]
                select(operations.c.id)
                .join(pages, pages.c.id == operations.c.page_id, isouter=True)
                .join(
                    studio_documents,
                    studio_documents.c.id == operations.c.studio_document_id,
                    isouter=True,
                )
                .join(
                    studio_chat_sessions,
                    studio_chat_sessions.c.id == operations.c.studio_session_id,
                    isouter=True,
                )
                .join(
                    session_document,
                    session_document.c.id == studio_chat_sessions.c.document_id,
                    isouter=True,
                )
                .where(
                    operations.c.status.in_(ACTIVE_OPERATION_STATUSES),
                    or_(
                        (
                            pages.c.chapter_id.in_(chapter_ids)
                            if chapter_ids
                            else False
                        ),
                        studio_documents.c.book_id == book_id,
                        session_document.c.book_id == book_id,
                    ),
                )
            ).scalars()
        ]
        if active_jobs or active_operation_ids:
            raise ContentLocked(
                "content is still referenced by active work",
                details={
                    "jobs": [
                        {
                            "jobId": str(row["id"]),
                            "status": str(row["status"]),
                        }
                        for row in active_jobs
                    ],
                    "operationIds": active_operation_ids,
                },
            )

    @staticmethod
    def _replace_book_tags(
        connection: object,
        book_id: str,
        tag_ids: list[str],
    ) -> None:
        if len(tag_ids) != len(set(tag_ids)):
            raise ValueError("tagIds must contain unique IDs")
        if tag_ids:
            found = set(
                connection.execute(  # type: ignore[attr-defined]
                    select(tags.c.id).where(
                        tags.c.id.in_(tag_ids),
                        tags.c.owner_user_id == effective_owner_id(),
                    )
                ).scalars()
            )
            if found != set(tag_ids):
                raise ContentNotFound("tag not found")
        connection.execute(  # type: ignore[attr-defined]
            delete(book_tags).where(book_tags.c.book_id == book_id)
        )
        if tag_ids:
            connection.execute(  # type: ignore[attr-defined]
                insert(book_tags),
                [
                    {"book_id": book_id, "tag_id": tag_id}
                    for tag_id in tag_ids
                ],
            )

    @staticmethod
    def _normalize_color(value: str) -> str:
        normalized = value.strip()
        if (
            len(normalized) != 7
            or not normalized.startswith("#")
            or any(character not in "0123456789abcdefABCDEF" for character in normalized[1:])
        ):
            raise ValueError("tag color must be a six-digit hexadecimal color")
        return normalized.lower()
