"""HTTP routes for the stage-2 content vertical slice."""

from __future__ import annotations

import json
from pathlib import Path
from tempfile import SpooledTemporaryFile
import uuid

from flask import Blueprint, Response, jsonify, request, send_file
from sqlalchemy import Engine

from src.backend_v2.api.request_helpers import (
    error_response as _error,
    integer_value as _integer_value,
    json_body as _json_body,
    require_idempotency_key as _require_idempotency_key,
    required_boolean as _required_boolean,
    required_integer as _required_integer,
    required_string as _required_string,
    validate_multipart_fields as _validate_multipart_fields,
)
from src.backend_v2.content.image_import import (
    ImageImportService,
    UnsupportedImage,
)
from src.backend_v2.content.media import AssetMediaService
from src.backend_v2.content.repository import (
    ContentConflict,
    ContentLocked,
    ContentNotFound,
    ContentRepository,
    IdempotencyConflict,
)
from src.backend_v2.editing.checkpoint import EDITOR_UPLOAD_LIMIT, PageCheckpoint
from src.backend_v2.storage.assets import AssetStorageService
from src.backend_v2.storage.database import read_transaction
from src.backend_v2.storage.platform_repositories import (
    FontRepository,
    PromptRepository,
    SettingsRepository,
)
from src.backend_v2.public_policy import PublicUserPolicyAccess
from src.backend_v2.runtime_profile import RuntimeProfile
from src.backend_v2.transfer.images import IMAGE_FORMATS, validate_image_format, write_export_image


def _asset_download_name(
    requested_name: str | None,
    *,
    asset_id: str,
    suffix: str,
) -> str:
    if requested_name:
        # This value is only a Content-Disposition filename, but still discard
        # caller-supplied path components and header control characters.
        candidate = (
            requested_name.replace("\\", "/")
            .rsplit("/", 1)[-1]
            .replace("\r", "")
            .replace("\n", "")
            .strip()
        )
        if candidate:
            return candidate if Path(candidate).suffix else f"{candidate}{suffix}"
    return f"{asset_id}{suffix}"


def create_content_blueprint(
    *,
    data_root,
    engine: Engine,
    profile: RuntimeProfile,
) -> Blueprint:
    blueprint = Blueprint("content_v2", __name__, url_prefix="/api/v2")
    public_access = PublicUserPolicyAccess(engine, profile)
    repository = ContentRepository(engine)
    settings_repository = SettingsRepository(engine)
    prompt_repository = PromptRepository(engine)
    font_repository = FontRepository(engine)
    storage = AssetStorageService(data_root, engine)
    importer = ImageImportService(
        data_root=data_root,
        repository=repository,
        storage=storage,
    )
    media = AssetMediaService(engine=engine, storage=storage)

    @blueprint.errorhandler(ContentNotFound)
    def not_found(error: ContentNotFound):
        return _error("not_found", str(error), 404)

    @blueprint.errorhandler(IdempotencyConflict)
    def idempotency_conflict(error: IdempotencyConflict):
        return _error("idempotency_conflict", str(error), 409)

    @blueprint.errorhandler(ContentConflict)
    def conflict(error: ContentConflict):
        return _error("revision_conflict", str(error), 409)

    @blueprint.errorhandler(ContentLocked)
    def locked(error: ContentLocked):
        return _error(
            "chapter_locked",
            str(error),
            423,
            details=error.details,
        )

    @blueprint.errorhandler(UnsupportedImage)
    def unsupported_image(error: UnsupportedImage):
        return _error("unsupported_image", str(error), 422)

    @blueprint.errorhandler(ValueError)
    def validation(error: ValueError):
        return _error("validation_error", str(error), 422)

    @blueprint.get("/books")
    def list_books() -> Response:
        tag_ids = tuple(
            value for value in request.args.get("tagIds", "").split(",") if value
        )
        return jsonify(
            {
                "items": repository.list_books(
                    search=request.args.get("search", ""),
                    tag_ids=tag_ids,
                    sort_by=request.args.get("sort_by", "updated_at"),
                    sort_order=request.args.get("sort_order", "desc"),
                )
            }
        )

    @blueprint.post("/books")
    def create_book() -> tuple[Response, int]:
        body = _book_body(update=False)
        tag_ids = body.get("tagIds", [])
        if not isinstance(tag_ids, list) or not all(
            isinstance(value, str) for value in tag_ids
        ):
            raise ValueError("tagIds must be a string array")
        cover = request.files.get("cover")
        cover_asset = importer.publish_cover(cover.stream) if cover else None
        created = repository.create_book(
            title=_required_string(body, "title"),
            tag_ids=tag_ids,
            cover_asset_id=cover_asset.id if cover_asset else None,
        )
        return jsonify(created), 201

    @blueprint.get("/books/<book_id>")
    def get_book(book_id: str) -> Response:
        return jsonify(repository.get_book(book_id))

    @blueprint.put("/books/<book_id>")
    def update_book(book_id: str) -> Response:
        body = _book_body(update=True)
        title = body.get("title")
        if title is not None and not isinstance(title, str):
            raise ValueError("title must be a string")
        tag_ids = body.get("tagIds")
        if tag_ids is not None and (
            not isinstance(tag_ids, list)
            or not all(isinstance(value, str) for value in tag_ids)
        ):
            raise ValueError("tagIds must be a string array")
        cover = request.files.get("cover")
        if not body and cover is None:
            raise ValueError("book update must contain at least one field")
        cover_asset = importer.publish_cover(cover.stream) if cover else None
        clear_cover = (
            _required_boolean(body, "clearCover")
            if "clearCover" in body
            else False
        )
        result = repository.update_book(
            book_id=book_id,
            title=title,
            tag_ids=tag_ids,
            cover_asset_id=cover_asset.id if cover_asset else None,
            replace_cover=cover_asset is not None or clear_cover,
        )
        return jsonify(result)

    @blueprint.delete("/books/<book_id>")
    def delete_book(book_id: str) -> Response:
        repository.delete_book(book_id)
        return jsonify({"deleted": True})

    @blueprint.post("/books/batch-delete")
    def batch_delete_books() -> Response:
        body = _json_body(allowed_keys={"bookIds"})
        book_ids = body.get("bookIds")
        if not isinstance(book_ids, list) or not all(
            isinstance(value, str) for value in book_ids
        ):
            raise ValueError("bookIds must be a string array")
        result = repository.batch_delete_books(book_ids)
        return jsonify(result)

    @blueprint.post("/books/batch-tags")
    def batch_tags() -> Response:
        body = _json_body(allowed_keys={"bookIds", "tagIds", "action"})
        book_ids = body.get("bookIds")
        tag_ids = body.get("tagIds")
        if (
            not isinstance(book_ids, list)
            or not all(isinstance(value, str) for value in book_ids)
            or not isinstance(tag_ids, list)
            or not all(isinstance(value, str) for value in tag_ids)
        ):
            raise ValueError("bookIds and tagIds must be string arrays")
        repository.batch_update_tags(
            book_ids=book_ids,
            tag_ids=tag_ids,
            action=_required_string(body, "action"),
        )
        return jsonify({"updated": len(book_ids)})

    @blueprint.get("/books/<book_id>/chapters")
    def list_chapters(book_id: str) -> Response:
        return jsonify(repository.list_chapters(book_id))

    @blueprint.post("/books/<book_id>/chapters")
    def create_chapter(book_id: str) -> tuple[Response, int]:
        body = _json_body(allowed_keys={"title"})
        created = repository.create_chapter(
            book_id=book_id,
            title=_required_string(body, "title"),
        )
        return jsonify(created), 201

    @blueprint.put("/chapters/<chapter_id>")
    def update_chapter(chapter_id: str) -> Response:
        body = _json_body(allowed_keys={"title"})
        return jsonify(
            repository.update_chapter(
                chapter_id=chapter_id,
                title=_required_string(body, "title"),
            )
        )

    @blueprint.delete("/chapters/<chapter_id>")
    def delete_chapter(chapter_id: str) -> Response:
        repository.delete_chapter(chapter_id)
        return jsonify({"deleted": True})

    @blueprint.put("/books/<book_id>/chapters/order")
    def reorder_chapters(book_id: str) -> Response:
        body = _json_body(allowed_keys={"orderedIds", "baseRevision"})
        ordered_ids = body.get("orderedIds")
        if not isinstance(ordered_ids, list) or not all(
            isinstance(item, str) for item in ordered_ids
        ):
            raise ValueError("orderedIds must be a string array")
        revision = repository.reorder_chapters(
            book_id=book_id,
            ordered_ids=ordered_ids,
            base_revision=_required_integer(
                body,
                "baseRevision",
                minimum=1,
            ),
        )
        return jsonify({"chapterOrderRevision": revision})

    @blueprint.get("/chapters/<chapter_id>/pages")
    def list_pages(chapter_id: str) -> Response:
        all_pages = _query_boolean("all", default=False)
        cursor = _integer_value(
            request.args.get("cursor", "0"),
            "cursor",
            minimum=0,
        )
        limit = _integer_value(
            request.args.get("limit", "50"),
            "limit",
            minimum=1,
        )
        return jsonify(
            repository.list_pages(
                chapter_id=chapter_id,
                after_ordinal=cursor,
                limit=limit,
                all_pages=all_pages,
            )
        )

    @blueprint.delete("/chapters/<chapter_id>/pages")
    def clear_chapter_pages(chapter_id: str) -> Response:
        deleted_count = repository.clear_chapter_pages(chapter_id)
        return jsonify({"deletedCount": deleted_count})

    @blueprint.get("/chapters/<chapter_id>/review")
    def get_chapter_review(chapter_id: str) -> Response:
        public_access.require_feature("translation")
        numbers = request.args.get("pages")
        ordinals = None if numbers is None else [
            _integer_value(n, "pages", minimum=1) for n in numbers.split(",")
        ]
        return jsonify(repository.get_chapter_review(chapter_id, ordinals=ordinals))

    @blueprint.put("/pages/<page_id>/review-feedback")
    def save_review_feedback(page_id: str) -> Response:
        public_access.require_feature("translation")
        body = _json_body(allowed_keys={"baseRevision", "documentRevision", "text"})
        return jsonify(repository.save_page_review_feedback(
            page_id=page_id,
            document_revision=_required_integer(body, "documentRevision", minimum=1),
            base_revision=_required_integer(body, "baseRevision", minimum=0),
            text=body.get("text"),
        ))

    @blueprint.get("/pages/<page_id>")
    def get_page(page_id: str) -> Response:
        return jsonify(repository.get_page_summary(page_id))

    @blueprint.put("/chapters/<chapter_id>/pages/order")
    def reorder_pages(chapter_id: str) -> Response:
        body = _json_body(allowed_keys={"orderedIds", "baseRevision"})
        ordered_ids = body.get("orderedIds")
        if not isinstance(ordered_ids, list) or not all(
            isinstance(value, str) for value in ordered_ids
        ):
            raise ValueError("orderedIds must be a string array")
        revision = repository.reorder_pages(
            chapter_id=chapter_id,
            ordered_ids=ordered_ids,
            base_revision=_required_integer(
                body,
                "baseRevision",
                minimum=1,
            ),
        )
        return jsonify({"pageOrderRevision": revision})

    @blueprint.delete("/pages/<page_id>")
    def delete_page(page_id: str) -> Response:
        repository.delete_page(page_id)
        return jsonify({"deleted": True})

    @blueprint.put("/pages/<page_id>/source")
    def replace_page_source(page_id: str) -> Response:
        idempotency_key = _require_idempotency_key()
        _validate_multipart_fields(
            allowed_form_keys={"baseSourceRevision"},
            allowed_file_keys={"file"},
        )
        upload = request.files.get("file")
        if upload is None:
            raise ValueError("multipart field 'file' is required")
        result, replayed = importer.replace_page_source(
            page_id=page_id,
            base_source_revision=_integer_value(
                request.form.get("baseSourceRevision"),
                "baseSourceRevision",
                minimum=1,
            ),
            upload=upload.stream,
            idempotency_key=idempotency_key,
        )
        response = jsonify(result)
        response.headers["Idempotency-Replayed"] = (
            "true" if replayed else "false"
        )
        return response

    @blueprint.get("/pages/<page_id>/document")
    def get_page_document(page_id: str) -> Response:
        return jsonify(repository.get_page_document(page_id))

    @blueprint.get("/pages/<page_id>/editor-document")
    def get_editor_document(page_id: str) -> Response:
        from src.backend_v2.editing.native import NativeEditor

        public_access.require_feature("editMode")
        with read_transaction(engine) as connection:
            if request.args.get("checkpoint") == "1":
                checkpoint = repository.page_checkpoint(connection, page_id)
                revision = checkpoint.document["documentRevision"]
                response = Response(checkpoint.encode(), mimetype="application/zip")
            else:
                revision = repository._page_document_revision(connection, page_id)
                payload = NativeEditor(repository.storage).read_document(connection, page_id)
                response = Response(payload, mimetype="application/x-photocraft")
        response.headers["X-Document-Revision"] = str(revision)
        response.headers["Cache-Control"] = "no-store"
        return response

    def query_layer_id() -> int | None:
        if "layerId" in request.args:
            return _integer_value(request.args["layerId"], "layerId", minimum=1)
        return None

    def inspect_page(page_id: str, *, commands: bool):
        from src.backend_v2.editing.native import NativeEditor

        public_access.require_feature("editMode")
        with read_transaction(engine) as connection:
            revision = repository._page_document_revision(connection, page_id)
            page = NativeEditor(storage).prepare(connection, page_id, layer_id=query_layer_id(),
                                                 inspect_layers=not commands, inspect_commands=commands)
        return revision, page

    @blueprint.get("/pages/<page_id>/layer-commands")
    def list_page_layer_commands(page_id: str) -> Response:
        revision, page = inspect_page(page_id, commands=True)
        return jsonify(pageId=page_id, documentRevision=revision, commands=page.commands)

    @blueprint.get("/pages/<page_id>/layers")
    def get_page_layers(page_id: str) -> Response:
        revision, page = inspect_page(page_id, commands=False)
        return jsonify(pageId=page_id, documentRevision=revision, width=page.width, height=page.height, layers=page.layers)

    def read_editor_upload(field: str) -> bytes:
        upload = request.files.get(field)
        if upload is None:
            raise ValueError(f"{field} is required")
        payload = upload.stream.read(EDITOR_UPLOAD_LIMIT + 1)
        if not payload or len(payload) > EDITOR_UPLOAD_LIMIT:
            raise ValueError("编辑文件为空或超过 128 MiB")
        return payload

    def layer_edit_request():
        public_access.require_feature("editMode")
        keys = {"baseRevision", "edits"}
        if request.mimetype == "multipart/form-data":
            _validate_multipart_fields(allowed_form_keys=keys, allowed_file_keys={"image"})
            image = read_editor_upload("image")
            revision = _integer_value(request.form.get("baseRevision"), "baseRevision", minimum=1)
            edits = json.loads(request.form.get("edits", "null"))
        else:
            body = _json_body(allowed_keys=keys)
            image = None
            revision = _required_integer(body, "baseRevision", minimum=1)
            edits = body.get("edits")
        if not isinstance(edits, list):
            raise ValueError("edits must be an array")
        return revision, edits, image

    @blueprint.post("/pages/<page_id>/layers/preview")
    def preview_page_layers(page_id: str) -> Response:
        from src.backend_v2.editing.native import NativeEditor

        revision, edits, image = layer_edit_request()
        view = {}
        if (layer := query_layer_id()) is not None:
            view["layerId"] = layer
        if "region" in request.args:
            view["region"] = [_integer_value(n, "region", minimum=0) for n in request.args["region"].split(",")]
        if "selection" in request.args:
            if view or request.args["selection"] != "1":
                raise ValueError("selection=1 exports the whole selection mask without region or layerId")
            view["selection"] = True
        with read_transaction(engine) as connection:
            page = repository._editing_state(connection, page_id)
            if page["document_revision"] != revision:
                raise ContentConflict("page document revision changed")
            if page["render_status"] in ("awaiting_repair", "repair_failed"):
                raise ContentConflict("请先完成底图修复或恢复页面备份")
            preview = NativeEditor(storage).prepare(connection, page_id, layer_edits=edits, layer_image=image,
                                                    render=True, reuse_upscale=False, preview_view=view)
        return Response(preview.translated, mimetype="image/png", headers={"Cache-Control": "no-store"})

    @blueprint.patch("/pages/<page_id>/layers")
    def update_page_layers(page_id: str) -> Response:
        revision, edits, image = layer_edit_request()
        result, replayed = repository.mutate_page_document(
            page_id=page_id, base_revision=revision, mutations=[], layer_edits=edits, layer_image=image,
            idempotency_key=_require_idempotency_key(),
        )
        response = jsonify(result)
        response.headers["Idempotency-Replayed"] = "true" if replayed else "false"
        return response

    @blueprint.get("/editor/fonts")
    def editor_fonts() -> Response:
        from src.backend_v2.rendering.fonts import font_metadata, resolve_font_paths

        public_access.require_feature("editMode")
        catalog = font_repository.list()
        with engine.connect() as connection:
            paths = {item["id"]: item["path"] for item in resolve_font_paths(
                connection, storage, [font["id"] for font in catalog],
            )}
        items = []
        for font in catalog:
            style, features, names = font_metadata(paths[font["id"]])
            items.append({**font, "url": f"/api/v2/editor/fonts/{font['id']}", "style": style,
                          "openTypeFeatures": features, "names": names})
        return jsonify({"items": items})

    @blueprint.get("/editor/layer-styles")
    def editor_layer_styles() -> Response:
        from src.backend_v2.editing.layer_styles import layer_style_groups

        public_access.require_feature("editMode")
        return jsonify({"groups": layer_style_groups()})

    @blueprint.get("/editor/layer-styles/imitate")
    def layer_style_imitation_configuration() -> Response:
        from src.backend_v2.editing.style_imitation import configuration

        public_access.require_feature("editMode")
        return jsonify(configuration(settings_repository))

    @blueprint.post("/editor/layer-styles/imitate")
    def imitate_layer_style() -> Response:
        from src.backend_v2.editing.native import NativeEditor
        from src.backend_v2.editing.style_imitation import StyleImitationError, imitate
        from src.backend_v2.font_matching.images import MAX_UPLOAD_BYTES

        public_access.require_feature("editMode")
        request.max_content_length = MAX_UPLOAD_BYTES + 64 * 1024
        _validate_multipart_fields(allowed_file_keys={"reference"})
        files = request.files.getlist("reference")
        if len(files) != 1:
            raise ValueError("请选择一张参考文字截图")
        try:
            result = imitate(settings_repository, NativeEditor(storage), files[0].stream.read(MAX_UPLOAD_BYTES + 1))
        except StyleImitationError as error:
            return _error("style_imitation_failed", str(error), 502)
        return jsonify(result)

    @blueprint.get("/pages/<page_id>/export.psd")
    def export_page_psd(page_id: str) -> Response:
        from io import BytesIO
        from src.backend_v2.editing.native import NativeEditor

        public_access.require_feature("editMode")
        with read_transaction(engine) as connection:
            repository._page_document_revision(connection, page_id)
            payload = NativeEditor(storage).export_psd(connection, page_id)
        return send_file(BytesIO(payload), mimetype="image/vnd.adobe.photoshop", as_attachment=True,
                         download_name=_asset_download_name(request.args.get("filename"), asset_id=page_id, suffix=".psd"), max_age=0)

    @blueprint.post("/pages/<page_id>/text-fit")
    def fit_text(page_id: str) -> Response:
        from src.backend_v2.editing.native import NativeEditor

        public_access.require_feature("editMode")
        body = _json_body(allowed_keys={"baseRevision", "bubbleIds"})
        ids = body.get("bubbleIds")
        if not isinstance(ids, list) or not ids or not all(isinstance(item, str) for item in ids):
            raise ValueError("bubbleIds must be a non-empty array of text layer IDs")
        with read_transaction(engine) as connection:
            document = repository._get_page_document(connection, page_id)
            if document["documentRevision"] != _required_integer(body, "baseRevision", minimum=1):
                raise ContentConflict("page document revision changed")
            items = {item["bubbleId"]: item for item in document["bubbles"]}
            if any(item not in items for item in ids):
                raise ContentNotFound("text layer not found on this page")
            fitted = NativeEditor(storage).fit_text(connection, page_id, list(dict.fromkeys(ids)))
        # Calculation only; the caller uses the ordinary document commit, undo and render path.
        return jsonify({"items": fitted})

    @blueprint.get("/editor/fonts/<font_id>")
    def editor_font(font_id: str) -> Response:
        from src.backend_v2.rendering.fonts import resolve_font_path

        public_access.require_feature("editMode")
        with engine.connect() as connection:
            path = resolve_font_path(connection, storage, font_id)
        return send_file(path, conditional=True, max_age=0)

    @blueprint.put("/pages/<page_id>/editor-document")
    def save_editor_document(page_id: str) -> Response:
        public_access.require_feature("editMode")
        _validate_multipart_fields(allowed_form_keys={"baseRevision", "snapshot"}, allowed_file_keys={"file"})
        payload = read_editor_upload("file")
        snapshot = json.loads(request.form["snapshot"]) if "snapshot" in request.form else None
        if snapshot is not None and not isinstance(snapshot, dict):
            raise ValueError("snapshot must be an object")
        checkpoint = None
        if request.args.get("checkpoint") == "1":
            if snapshot is not None:
                raise ValueError("恢复页面备份时不能另传快照")
            checkpoint = PageCheckpoint.decode(payload)
        result, replayed = repository.mutate_page_document(
            page_id=page_id,
            base_revision=_integer_value(request.form.get("baseRevision"), "baseRevision", minimum=1),
            mutations=[], editor_document=payload if checkpoint is None else None,
            idempotency_key=_require_idempotency_key(), editor_metadata=snapshot, checkpoint=checkpoint,
        )
        response = jsonify(result)
        response.headers["Idempotency-Replayed"] = "true" if replayed else "false"
        return response

    @blueprint.get("/pages/<page_id>/render-status")
    def get_page_render_status(page_id: str) -> Response:
        page = repository.get_page_summary(page_id)
        return jsonify(
            {
                "pageId": page["id"],
                "documentRevision": page["documentRevision"],
                "renderedRevision": page["renderedRevision"],
                "renderStatus": page["renderStatus"],
                "cleanUrl": page["cleanUrl"],
                "translatedUrl": page["translatedUrl"],
            }
        )

    @blueprint.patch("/chapters/<chapter_id>/settings-memory")
    def update_chapter_settings_memory(chapter_id: str) -> Response:
        body = _json_body(allowed_keys={"payload", "baseRevision"})
        payload = body.get("payload")
        if not isinstance(payload, dict):
            raise ValueError("payload must be an object")
        return jsonify(
            repository.update_chapter_settings_memory(
                chapter_id=chapter_id,
                base_revision=_required_integer(
                    body,
                    "baseRevision",
                    minimum=1,
                ),
                payload=payload,
            )
        )

    @blueprint.patch("/chapters/<chapter_id>/last-visited-page")
    def update_last_visited_page(chapter_id: str) -> Response:
        body = _json_body(allowed_keys={"pageId"})
        return jsonify(
            repository.update_last_visited_page(
                chapter_id=chapter_id,
                page_id=_required_string(body, "pageId"),
            )
        )

    @blueprint.get("/books/<book_id>/translation-constraints")
    def get_translation_constraints(book_id: str) -> Response:
        return jsonify(repository.get_constraints(book_id))

    @blueprint.put("/books/<book_id>/translation-constraints")
    def update_translation_constraints(book_id: str) -> Response:
        body = _json_body(allowed_keys={"payload", "baseRevision"})
        payload = body.get("payload")
        if not isinstance(payload, dict):
            raise ValueError("payload must be an object")
        return jsonify(
            repository.update_constraints(
                book_id=book_id,
                base_revision=_required_integer(
                    body,
                    "baseRevision",
                    minimum=1,
                ),
                payload=payload,
            )
        )

    @blueprint.patch("/pages/<page_id>/document")
    def mutate_page_document(page_id: str) -> Response:
        public_access.require_feature("editMode")
        idempotency_key = _require_idempotency_key()
        body = _json_body(
            allowed_keys={
                "baseRevision",
                "mutations",
                "defaultFontId",
                "pageStyleDefaultsPatch",
                "propagateStyleFields",
                "readingOrder",
                "layerStyle",
            }
        )
        mutations = body.get("mutations")
        if not isinstance(mutations, list):
            raise ValueError("mutations must be an array")
        style_patch = body.get("pageStyleDefaultsPatch")
        if isinstance(style_patch, dict) and "inpaintMethod" in style_patch:
            public_access.require_inpaint_method(style_patch["inpaintMethod"])
        for mutation in mutations:
            if not isinstance(mutation, dict):
                continue
            fields = mutation.get("fields")
            if isinstance(fields, dict) and "inpaintMethod" in fields:
                public_access.require_inpaint_method(fields["inpaintMethod"])
        optional_arguments: dict[str, object] = {}
        if "defaultFontId" in body:
            optional_arguments["default_font_id"] = body["defaultFontId"]
        if "readingOrder" in body:
            optional_arguments["reading_order"] = body["readingOrder"]
        result, replayed = repository.mutate_page_document(
            page_id=page_id,
            base_revision=_required_integer(
                body,
                "baseRevision",
                minimum=1,
            ),
            mutations=mutations,
            idempotency_key=idempotency_key,
            page_style_defaults_patch=_optional_object(
                body,
                "pageStyleDefaultsPatch",
            ),
            propagate_style_fields=_optional_string_array(
                body,
                "propagateStyleFields",
            ),
            layer_style=_optional_object(body, "layerStyle"),
            **optional_arguments,
        )
        response = jsonify(result)
        response.headers["Idempotency-Replayed"] = (
            "true" if replayed else "false"
        )
        return response

    def mutate_single_bubble(
        *,
        page_id: str,
        operation: str,
        bubble_id: str | None = None,
    ) -> Response:
        public_access.require_feature("editMode")
        idempotency_key = _require_idempotency_key()
        body = _json_body(
            allowed_keys=(
                {"baseRevision"}
                if operation == "delete"
                else {"baseRevision", "fields"}
            )
        )
        if operation == "delete":
            fields: dict[str, object] = {}
        else:
            fields_value = body.get("fields")
            if not isinstance(fields_value, dict):
                raise ValueError("fields must be an object")
            fields = fields_value
            if "inpaintMethod" in fields:
                public_access.require_inpaint_method(fields["inpaintMethod"])
        correlation_id = str(
            uuid.uuid5(
                uuid.NAMESPACE_URL,
                f"{page_id}:{operation}:{bubble_id or ''}:{idempotency_key}",
            )
        )
        mutation: dict[str, object] = {
            "op": operation,
            "clientMutationId": correlation_id,
            "fields": fields,
        }
        if bubble_id is not None:
            mutation["bubbleId"] = bubble_id
        result, replayed = repository.mutate_page_document(
            page_id=page_id,
            base_revision=_required_integer(
                body,
                "baseRevision",
                minimum=1,
            ),
            mutations=[mutation],
            idempotency_key=idempotency_key,
        )
        response = jsonify(result)
        response.headers["Idempotency-Replayed"] = (
            "true" if replayed else "false"
        )
        return response

    @blueprint.post("/pages/<page_id>/bubbles")
    def create_page_bubble(page_id: str) -> Response:
        return mutate_single_bubble(page_id=page_id, operation="create")

    @blueprint.patch("/pages/<page_id>/bubbles/<bubble_id>")
    def patch_page_bubble(page_id: str, bubble_id: str) -> Response:
        return mutate_single_bubble(
            page_id=page_id,
            operation="patch",
            bubble_id=bubble_id,
        )

    @blueprint.delete("/pages/<page_id>/bubbles/<bubble_id>")
    def delete_page_bubble(page_id: str, bubble_id: str) -> Response:
        return mutate_single_bubble(
            page_id=page_id,
            operation="delete",
            bubble_id=bubble_id,
        )

    @blueprint.post("/chapters/<chapter_id>/pages")
    def import_page(chapter_id: str):
        idempotency_key = _require_idempotency_key()
        _validate_multipart_fields(
            allowed_form_keys={"logicalPath", "textStyle"},
            allowed_file_keys={"file"},
        )
        upload = request.files.get("file")
        if upload is None:
            raise ValueError("multipart field 'file' is required")
        logical_path = str(request.form.get("logicalPath", "")).strip()
        if not logical_path:
            raise ValueError("multipart field 'logicalPath' is required")
        raw_text_style = request.form.get("textStyle", "")
        try:
            text_style = json.loads(raw_text_style)
        except json.JSONDecodeError as exc:
            raise ValueError(
                "multipart field 'textStyle' must be a JSON object"
            ) from exc
        if not isinstance(text_style, dict):
            raise ValueError("multipart field 'textStyle' must be a JSON object")
        result, replayed = importer.import_page(
            chapter_id=chapter_id,
            logical_path=logical_path,
            text_style=text_style,
            upload=upload.stream,
            idempotency_key=idempotency_key,
        )
        response = jsonify(result)
        response.headers["Idempotency-Replayed"] = "true" if replayed else "false"
        return response, 200 if replayed else 201

    @blueprint.get("/assets/<asset_id>")
    def get_asset(asset_id: str):
        asset = media.locate(asset_id)
        if asset is None:
            return _error("asset_missing", "asset does not exist or failed integrity", 404)
        if "imageFormat" in request.args:
            image_format = validate_image_format(request.args["imageFormat"])
            if request.args.get("download") != "1" or not asset.mime_type.startswith("image/"):
                raise ValueError("imageFormat requires an image download")
            suffix, mime = IMAGE_FORMATS[image_format]
            directory = storage.data_root / "temp" / "exports"
            directory.mkdir(parents=True, exist_ok=True)
            output = SpooledTemporaryFile(max_size=8 * 1024 * 1024, dir=directory)
            try:
                write_export_image(asset.path, output, image_format)
                output.seek(0)
                name = _asset_download_name(request.args.get("filename"), asset_id=asset_id, suffix=suffix)
                response = send_file(output, mimetype=mime, as_attachment=True,
                                     download_name=str(Path(name).with_suffix(suffix)), max_age=0, etag=False)
            except BaseException:
                output.close()
                raise
            response.call_on_close(output.close)
            response.headers["Cache-Control"] = "no-store"
            return response
        response = send_file(
            asset.path,
            mimetype=asset.mime_type,
            conditional=True,
            etag=asset.checksum,
            last_modified=asset.created_at,
            max_age=31536000,
            as_attachment=request.args.get("download") == "1",
            download_name=(
                _asset_download_name(
                    request.args.get("filename"),
                    asset_id=asset_id,
                    suffix=asset.path.suffix,
                )
                if request.args.get("download") == "1"
                else None
            ),
        )
        response.headers["Cache-Control"] = "public, max-age=31536000, immutable"
        return response

    @blueprint.post("/quick-workspace/reset")
    def reset_quick_workspace() -> Response:
        return jsonify(repository.reset_quick_workspace())

    @blueprint.get("/translation/bootstrap")
    def translation_bootstrap() -> Response:
        book_id = request.args.get("bookId")
        chapter_id = request.args.get("chapterId")
        if book_id is not None or chapter_id is not None:
            if not book_id or not book_id.strip() or not chapter_id or not chapter_id.strip():
                raise ValueError("bookId and chapterId must be non-empty strings")
        result = repository.translation_bootstrap(
            book_id=book_id,
            chapter_id=chapter_id,
            page_limit=_integer_value(request.args["pageLimit"], "pageLimit", minimum=1)
            if "pageLimit" in request.args else None,
        )
        result["settings"] = settings_repository.load()
        result["fonts"] = font_repository.list()
        result["prompts"] = [
            prompt
            for prompt in prompt_repository.list()
            if prompt["type"] in {"translate", "textbox"}
        ]
        return jsonify(result)

    @blueprint.post("/quick-workspace/promote")
    def promote_quick_workspace() -> Response:
        body = _json_body(
            allowed_keys={"mode", "chapterTitle", "title", "bookId"}
        )
        mode = _required_string(body, "mode")
        if mode not in {"new_book", "existing_book"}:
            raise ValueError("mode must be new_book or existing_book")
        chapter_title = _required_string(body, "chapterTitle")
        if mode == "new_book":
            if "bookId" in body:
                raise ValueError("bookId is not valid for new_book mode")
            new_book_title = _required_string(body, "title")
            target_book_id = None
        else:
            if "title" in body:
                raise ValueError("title is not valid for existing_book mode")
            new_book_title = None
            target_book_id = _required_string(body, "bookId")
        return jsonify(
            repository.promote_quick_workspace(
                chapter_title=chapter_title,
                new_book_title=new_book_title,
                target_book_id=target_book_id,
            )
        )

    @blueprint.get("/tags")
    def list_tags() -> Response:
        return jsonify({"items": repository.list_tags()})

    @blueprint.post("/tags")
    def create_tag() -> tuple[Response, int]:
        body = _json_body(allowed_keys={"name", "color"})
        return (
            jsonify(
                repository.create_tag(
                    name=_required_string(body, "name"),
                    color=_required_string(body, "color"),
                )
            ),
            201,
        )

    @blueprint.put("/tags/<tag_id>")
    def update_tag(tag_id: str) -> Response:
        body = _json_body(allowed_keys={"name", "color"})
        return jsonify(
            repository.update_tag(
                tag_id=tag_id,
                name=_required_string(body, "name"),
                color=_required_string(body, "color"),
            )
        )

    @blueprint.delete("/tags/<tag_id>")
    def delete_tag(tag_id: str) -> Response:
        repository.delete_tag(tag_id)
        return jsonify({"deleted": True})

    return blueprint


def _book_body(*, update: bool) -> dict[str, object]:
    allowed_keys = {"title", "tagIds"}
    if update:
        allowed_keys.add("clearCover")
    if request.is_json:
        return _json_body(allowed_keys=allowed_keys)
    _validate_multipart_fields(
        allowed_form_keys=allowed_keys,
        allowed_file_keys={"cover"},
    )
    body: dict[str, object] = {}
    if not update or "title" in request.form:
        body["title"] = request.form.get("title", "")
    if not update or "tagIds" in request.form:
        raw_tags = request.form.get("tagIds", "[]")
        try:
            body["tagIds"] = json.loads(raw_tags)
        except json.JSONDecodeError as exc:
            raise ValueError("tagIds must be a JSON string array") from exc
    if update and "clearCover" in request.form:
        body["clearCover"] = _multipart_boolean("clearCover")
    return body


def _multipart_boolean(key: str) -> bool:
    value = request.form[key].strip().casefold()
    if value in {"1", "true"}:
        return True
    if value in {"0", "false"}:
        return False
    raise ValueError(f"{key} must be a boolean")


def _query_boolean(key: str, *, default: bool) -> bool:
    value = request.args.get(key)
    if value is None:
        return default
    normalized = value.strip().casefold()
    if normalized in {"1", "true"}:
        return True
    if normalized in {"0", "false"}:
        return False
    raise ValueError(f"{key} must be a boolean")


def _optional_object(
    body: dict[str, object],
    key: str,
) -> dict[str, object] | None:
    if key not in body:
        return None
    value = body[key]
    if not isinstance(value, dict):
        raise ValueError(f"{key} must be an object")
    return value


def _optional_string_array(
    body: dict[str, object],
    key: str,
) -> list[str] | None:
    if key not in body:
        return None
    value = body[key]
    if not isinstance(value, list) or not all(
        isinstance(item, str) for item in value
    ):
        raise ValueError(f"{key} must be a string array")
    return value
