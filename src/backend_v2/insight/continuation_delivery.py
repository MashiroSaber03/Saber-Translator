"""Open a continuation's adopted artwork in an ordinary editable chapter."""

from __future__ import annotations

import json
from pathlib import Path
import uuid
from collections.abc import Mapping
from typing import Any

from sqlalchemy import Engine, delete, insert, select, update
from sqlalchemy.engine import Connection
from sqlalchemy.sql import func

from src.backend_v2.auth.ownership import effective_owner_id
from src.backend_v2.content.repository import ContentRepository, natural_sort_key
from src.backend_v2.editing.native import NativeEditor
from src.backend_v2.insight.continuation_artwork import fit_lettering_to_artwork, lettering_lines
from src.shared.continuation_guide import pixel_box
from src.backend_v2.insight.repository import (
    InsightConflict, InsightNotFound, mark_book_insight_derived_stale,
)
from src.backend_v2.rendering.fonts import resolve_font_path
from src.backend_v2.serialization import canonical_json
from src.backend_v2.storage.assets import AssetStorageService
from src.backend_v2.storage.database import immediate_transaction
from src.backend_v2.storage.schema import (
    assets,
    books,
    bubbles,
    chapters,
    continuation_image_versions,
    continuation_pages,
    continuation_projects,
    page_assets,
    pages,
)
from src.backend_v2.timestamps import utcnow
from src.core.config_models import BubbleState


def typesetting_page_path(ordinal: int) -> str:
    return f"续写-{ordinal:06d}.png"


def typesetting_chapter(connection: Connection, chapter_id: str | None):
    """Look up a saved lettering chapter without opening or synchronizing it."""
    if not chapter_id:
        return None
    return connection.execute(
        select(chapters.c.id, chapters.c.book_id)
        .join(books, books.c.id == chapters.c.book_id)
        .where(chapters.c.id == chapter_id, books.c.owner_user_id == effective_owner_id())
    ).mappings().one_or_none()


def open_typesetting_chapter(
    engine: Engine, data_root: Path, book_id: str, *, page_ordinal: int | None = None,
    episode: int | None = None,
) -> dict[str, object]:
    """Synchronize adopted artwork while keeping the chapter's editable layers."""
    owner_id = effective_owner_id()
    with immediate_transaction(engine) as connection:
        query = (
            select(continuation_projects, books.c.title.label("source_title"))
            .join(books, books.c.id == continuation_projects.c.book_id)
            .where(
                continuation_projects.c.book_id == book_id,
                books.c.owner_user_id == owner_id,
            )
        )
        if episode is not None:
            query = query.where(continuation_projects.c.episode == episode)
        project = connection.execute(query.order_by(
            continuation_projects.c.episode.desc(),
        ).limit(1)).mappings().one_or_none()
        if project is None:
            raise InsightNotFound("没有找到这本书的续写草稿")

        content = json.loads(project["payload_json"])
        chapter = typesetting_chapter(connection, content.get("typesettingChapterId"))
        images = connection.execute(
            select(
                continuation_pages.c.ordinal,
                continuation_image_versions.c.asset_id,
                continuation_image_versions.c.thumbnail_asset_id,
                continuation_image_versions.c.dialogue_layout_json,
                func.coalesce(
                    func.json_extract(continuation_image_versions.c.generation_json, "$.readingOrder"),
                    func.json_extract(continuation_pages.c.payload_json, "$.readingOrder"),
                    "rtl",
                ).label("reading_order"),
            )
            .join(
                continuation_image_versions,
                continuation_image_versions.c.continuation_page_id == continuation_pages.c.id,
            )
            .where(
                continuation_pages.c.project_id == project["id"],
                continuation_image_versions.c.is_active.is_(True),
            )
            .order_by(continuation_pages.c.ordinal)
        ).mappings().all()
        if chapter is None:
            if not images:
                raise InsightConflict("先生成并采用至少一页画面，再开始排字")
            draft_book_id = connection.scalar(select(chapters.c.book_id).join(
                continuation_projects,
                chapters.c.id == func.json_extract(continuation_projects.c.payload_json, "$.typesettingChapterId"),
            ).join(books, books.c.id == chapters.c.book_id).where(
                continuation_projects.c.book_id == book_id, books.c.owner_user_id == owner_id,
            ).order_by(continuation_projects.c.episode).limit(1))
            if draft_book_id is None:
                draft_book_id = ContentRepository.insert_library_book(
                    connection, title=f"{project['source_title'][:494]} · 续写",
                    cover_asset_id=str(images[0]["asset_id"]),
                )["id"]
            chapter = {"id": str(uuid.uuid4()), "book_id": draft_book_id}
            occupied = set(connection.scalars(select(chapters.c.ordinal).where(
                chapters.c.book_id == draft_book_id,
            )))
            chapter_number = project["episode"]
            if chapter_number in occupied:
                chapter_number = max(occupied) + 1
            connection.execute(insert(chapters).values(
                **chapter, ordinal=chapter_number, title=f"续写第 {project['episode']} 话",
            ))
            content["typesettingChapterId"] = chapter["id"]
            connection.execute(
                update(continuation_projects)
                .where(continuation_projects.c.id == project["id"])
                .values(payload_json=canonical_json(content), updated_at=utcnow())
            )

        chapter_id = str(chapter["id"])
        current_source = page_assets.alias("current_source")
        imported = connection.execute(
            select(
                pages.c.id, pages.c.logical_source_path, pages.c.ordinal,
                pages.c.source_revision, pages.c.document_revision,
                current_source.c.asset_id,
            )
            .join(current_source, (current_source.c.page_id == pages.c.id)
                  & (current_source.c.role == "source"))
            .where(pages.c.chapter_id == chapter_id)
            .order_by(pages.c.ordinal)
        ).mappings().all()
        by_path = {page["logical_source_path"]: page for page in imported}
        page_ids = {path: page["id"] for path, page in by_path.items()}
        saved_source_modes = {
            (ordinal, asset_id): independently_lettered
            for ordinal, asset_id, independently_lettered in connection.execute(
                select(continuation_pages.c.ordinal, continuation_image_versions.c.asset_id,
                       continuation_image_versions.c.dialogue_layout_json.is_not(None))
                .join(continuation_pages, continuation_pages.c.id == continuation_image_versions.c.continuation_page_id)
                .where(continuation_pages.c.project_id == project["id"],
                       continuation_image_versions.c.asset_id.in_(page["asset_id"] for page in imported))
            )
        }
        next_ordinal = imported[-1]["ordinal"] if imported else 0
        added = updated = 0
        target = None
        storage = AssetStorageService(data_root, engine)
        editor = NativeEditor(storage)
        for image in images:
            logical_path = typesetting_page_path(image["ordinal"])
            page = by_path.get(logical_path)
            if page is None or page["asset_id"] != image["asset_id"]:
                if (page is not None and image["dialogue_layout_json"] is None
                        and saved_source_modes.get((image["ordinal"], page["asset_id"])) is not False
                        and connection.scalar(select(page_assets.c.asset_id).where(
                            page_assets.c.page_id == page["id"], page_assets.c.role == "editor_document",
                        ))):
                    # Keep the native lettering available when this edition is chosen again.
                    if image["ordinal"] == page_ordinal:
                        raise InsightConflict("这页已采用含字画面。切回独立排字版本可继续编辑已保存的文字。")
                    continue
                if added + updated == 0:
                    ContentRepository.assert_chapter_writable(connection, chapter_id)
                if page is None:
                    next_ordinal += 1
                    added += 1
                    page_id = ContentRepository.insert_source_page(
                        connection,
                        chapter_id=chapter_id,
                        ordinal=next_ordinal,
                        logical_path=logical_path,
                        source_asset_id=image["asset_id"],
                        thumbnail_asset_id=image["thumbnail_asset_id"],
                    )
                    page_ids[logical_path] = page_id
                    _insert_dialogue(connection, editor, page_id, image)
                else:
                    _update_artwork(connection, editor, page, image)
                    _insert_dialogue(connection, editor, str(page["id"]), image)
                    updated += 1
            if image["ordinal"] == page_ordinal:
                target = page_ids[logical_path]
        if added:
            sorted_ids = [page_ids[path] for path in sorted(page_ids, key=natural_sort_key)]
            if sorted_ids != list(page_ids.values()):
                ContentRepository.write_page_ordinals(connection, chapter_id, sorted_ids)
            connection.execute(
                update(chapters)
                .where(chapters.c.id == chapter_id)
                .values(page_order_revision=chapters.c.page_order_revision + 1, updated_at=utcnow())
            )
        if updated:
            mark_book_insight_derived_stale(connection, book_id=chapter["book_id"], now=utcnow())
        unplaced = unplaced_dialogue_paths(connection, chapter_id)
        return {
            "bookId": chapter["book_id"], "chapterId": chapter_id,
            "pagesAdded": added, "pagesUpdated": updated, "pageId": target,
            "pendingDialoguePages": [image["ordinal"] for image in images
                                     if image["dialogue_layout_json"] is not None
                                     and typesetting_page_path(image["ordinal"]) in unplaced],
        }


def unplaced_dialogue_paths(connection: Connection, chapter_id: str | None) -> set[str]:
    if not chapter_id:
        return set()
    return set(connection.scalars(select(pages.c.logical_source_path).join(
        bubbles, bubbles.c.page_id == pages.c.id,
    ).where(
        pages.c.chapter_id == chapter_id,
        func.json_extract(bubbles.c.payload_json, "$.originalText") != "",
        func.json_extract(bubbles.c.payload_json, "$.translatedText") == "",
    )))


def _insert_dialogue(connection, editor, page_id, image) -> None:
    layout = image["dialogue_layout_json"]
    if layout is None or connection.scalar(select(page_assets.c.asset_id).where(
        page_assets.c.page_id == page_id, page_assets.c.role == "editor_document",
    )):
        return
    source = connection.execute(select(assets.c.relative_path, assets.c.width, assets.c.height).where(
        assets.c.id == image["asset_id"],
    )).one()
    lines = lettering_lines(json.loads(layout))
    positions = fit_lettering_to_artwork(editor.storage.resolve_relative_path(source.relative_path), lines,
                                        reading_order=image["reading_order"])
    documents = []
    for line, position in zip(lines, positions, strict=True):
        left, top, right, bottom = position or pixel_box(line["box"], (source.width, source.height))
        width, height = right - left, bottom - top
        direction = line["direction"]
        size = min(min(width, height), round((width * height / len(line["text"])) ** .5 * .8))
        payload = BubbleState(
            original_text="" if position else line["text"],
            translated_text=line["text"] if position else "", coords=(left, top, right, bottom),
            font_size=max(1, size), text_direction=direction, auto_text_direction=direction,
            inline_align="start" if direction == "vertical" else "center",
            stroke_enabled=False,
        ).to_dict()
        payload.pop("fontFamily")
        documents.append({"bubbleId": str(uuid.uuid4()), "fontId": None, "payload": payload})
    revision, font_id = connection.execute(
        select(pages.c.document_revision, pages.c.default_font_id).where(pages.c.id == page_id)
    ).one()
    if any(positions):
        # Keep the initial whitespace budget, but measure actual glyphs and
        # line breaks with the same font and engine that will draw this page.
        font = resolve_font_path(connection, editor.storage, font_id)
        sizes = editor.fit_payloads(
            [dict(item["payload"], fontFamily=font) for item in documents],
            fonts=editor.font_files(connection, page_id, documents),
            size_limits={str(i): item["payload"]["fontSize"] for i, item in enumerate(documents)},
        )
        for index, size in sizes.items():
            documents[int(index)]["payload"]["fontSize"] = size
    result = editor.prepare(connection, page_id, documents=documents, render=True)
    connection.execute(update(pages).where(pages.c.id == page_id).values(
        document_revision=revision + 1, rendered_revision=revision + 1, render_status="ready", updated_at=utcnow(),
    ))
    editor.publish(connection, page_id, revision + 1, result)


def adopted_pages(connection: Connection, project):
    """Pair adopted artwork with the editor document for that same source."""
    chapter_id = json.loads(project["payload_json"]).get("typesettingChapterId")
    current_source, translated, document = (page_assets.alias(role) for role in ("source", "translated", "editor_document"))
    lettered = {
        row.logical_source_path: row
        for row in connection.execute(
            select(
                pages.c.id, pages.c.logical_source_path, pages.c.reading_order_json,
                current_source.c.asset_id.label("source_id"),
                translated.c.asset_id.label("result_id"),
            )
            .join(current_source, (current_source.c.page_id == pages.c.id) & (current_source.c.role == "source"))
            .join(document, (document.c.page_id == pages.c.id) & (document.c.role == "editor_document"))
            .outerjoin(translated, (translated.c.page_id == pages.c.id) & (translated.c.role == "translated")
                       & (translated.c.input_source_revision == pages.c.source_revision)
                       & (translated.c.input_document_revision == pages.c.document_revision))
            .where(pages.c.chapter_id == chapter_id)
        )
    } if chapter_id else {}
    for row in connection.execute(select(
        continuation_pages.c.ordinal, continuation_image_versions.c.asset_id,
        continuation_image_versions.c.thumbnail_asset_id,
        continuation_image_versions.c.dialogue_layout_json,
        func.json_extract(continuation_image_versions.c.generation_json, "$.dialogueText").label("dialogue"),
    ).join(continuation_image_versions, continuation_image_versions.c.continuation_page_id == continuation_pages.c.id)
        .where(continuation_pages.c.project_id == project["id"], continuation_image_versions.c.is_active.is_(True))
        .order_by(continuation_pages.c.ordinal)):
        rendered = lettered.get(typesetting_page_path(row.ordinal))
        if rendered is not None and rendered.source_id != row.asset_id:
            if row.dialogue_layout_json is not None:
                raise InsightConflict(f"第 {row.ordinal} 页排字与采用的画面不一致，请打开排字页同步后再继续")
            rendered = None
        yield row, rendered


def typeset_dialogue(connection: Connection, document) -> str:
    """Read the saved text in reading order, including lines still pending placement."""
    rows = connection.execute(
        select(bubbles.c.id, bubbles.c.payload_json)
        .where(bubbles.c.page_id == document.id)
        .order_by(bubbles.c.ordinal)
    )
    texts = {key: json.loads(payload) for key, payload in rows}
    order = json.loads(document.reading_order_json) if document.reading_order_json else texts
    lines = (texts[key].get("translatedText") or texts[key].get("originalText") for key in order)
    return "\n".join(filter(None, lines))


def continuation_export_images(connection: Connection, project) -> list[dict[str, Any]]:
    """Export each adopted page with its current saved lettering, when present."""
    images = []
    for row, rendered in adopted_pages(connection, project):
        if rendered is not None and not rendered.result_id:
            raise InsightConflict(f"第 {row.ordinal} 页排字尚未出图，请保存出图后再导出")
        images.append({"ordinal": row.ordinal, "assetId": rendered.result_id if rendered else row.asset_id})
    return images


def _update_artwork(
    connection: Connection, editor: NativeEditor,
    page: Mapping[str, Any], image: Mapping[str, Any],
) -> None:
    page_id = page["id"]
    ContentRepository.assert_page_operation_idle(connection, page_id)
    has_native = connection.scalar(select(page_assets.c.asset_id).where(
        page_assets.c.page_id == page_id, page_assets.c.role == "editor_document",
    )) is not None
    has_layout = has_native or connection.scalar(
        select(bubbles.c.id).where(bubbles.c.page_id == page_id).limit(1)
    ) is not None
    source_revision = page["source_revision"] + 1
    document_revision = page["document_revision"] + 1
    background = None
    if has_native:
        records = {row.id: row for row in connection.execute(
            select(assets.c.id, assets.c.width, assets.c.height, assets.c.relative_path)
            .where(assets.c.id.in_((page["asset_id"], image["asset_id"])))
        )}
        previous, current = records[page["asset_id"]], records[image["asset_id"]]
        if (previous.width, previous.height) != (current.width, current.height):
            raise InsightConflict(f"第 {image['ordinal']} 页新版尺寸与已排字画布不同，请采用同尺寸画面")
        background = editor.storage.resolve_relative_path(current.relative_path).read_bytes()
    ContentRepository.bind_replaced_source(
        connection, page_id, source_revision, image["asset_id"], image["thumbnail_asset_id"],
    )
    connection.execute(delete(page_assets).where(
        page_assets.c.page_id == page_id,
        page_assets.c.role.not_in(("source", "thumbnail_source", "editor_document")),
    ))
    connection.execute(update(pages).where(pages.c.id == page_id).values(
        source_revision=source_revision,
        document_revision=document_revision,
        rendered_revision=document_revision if has_layout else None,
        render_status="ready" if has_layout else "not_rendered",
        updated_at=utcnow(),
    ))
    if has_layout:
        result = editor.prepare(connection, page_id, background=background, render=True)
        editor.publish(connection, page_id, document_revision, result)
