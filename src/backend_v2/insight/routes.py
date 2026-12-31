"""Manga Insight v2 query surface and durable task commands."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import threading
import time
from collections.abc import Mapping
from typing import Any

from flask import Blueprint, Response, jsonify, request, stream_with_context
from sqlalchemy import Engine

from src.backend_v2.api.request_helpers import (
    error_response as _error,
    integer_value as _integer_value,
    json_body as _json_body,
    required_boolean as _required_boolean,
    required_integer as _required_integer,
    require_idempotency_key as _require_idempotency_key,
    required_string as _required_string,
    validate_multipart_fields as _validate_multipart_fields,
)
from src.backend_v2.redaction import redact_sensitive_text
from src.backend_v2.insight.commands import InsightAnalysisCommandService
from src.backend_v2.insight.drafts import AnalysisDrafts
from src.backend_v2.content.image_import import ImageImportService
from src.backend_v2.content.repository import ContentConflict, ContentLocked, ContentRepository
from src.backend_v2.insight.continuation import (
    ContinuationCommandService,
    ContinuationRepository,
)
from src.backend_v2.insight.continuation_artwork import artwork_box
from src.backend_v2.insight.continuation_delivery import open_typesetting_chapter
from src.backend_v2.insight.derived import (
    InsightDerivedCommandService,
    InsightDerivedRepository,
)
from src.backend_v2.insight.exports import (
    InsightExportCommandService,
    build_current_export,
)
from src.backend_v2.insight.repository import (
    InsightConflict,
    InsightLocked,
    InsightNotFound,
    InsightRepository,
)
from src.backend_v2.insight.qa import (
    DefaultQAApiAlgorithms,
    InsightQACommandService,
    QAApiAlgorithms,
    QAConflict,
    TransientRequestRepository,
    citations_for,
    select_candidates,
    validate_retrieval_candidates,
)
from src.backend_v2.jobs.repository import JobConflict
from src.backend_v2.storage.assets import AssetStorageService
from src.shared.user_logging import (
    log_result,
    log_step_failed,
    log_step_finished,
    log_step_started,
    user_log_context,
)
from src.backend_v2.public_policy import PublicUserPolicyAccess
from src.backend_v2.runtime_profile import RuntimeProfile


def create_insight_blueprint(
    *,
    engine: Engine,
    data_root: Path,
    qa_algorithms: QAApiAlgorithms | None = None,
    profile: RuntimeProfile,
) -> Blueprint:
    blueprint = Blueprint("insight_v2", __name__, url_prefix="/api/v2/insight")
    public_access = PublicUserPolicyAccess(engine, profile)
    repository = InsightRepository(engine)
    commands = InsightAnalysisCommandService(engine)
    drafts = AnalysisDrafts(engine)
    derived = InsightDerivedRepository(engine)
    derived_commands = InsightDerivedCommandService(engine)
    export_commands = InsightExportCommandService(engine)
    continuation = ContinuationRepository(engine)
    qa_requests = TransientRequestRepository(engine)
    qa_commands = InsightQACommandService(
        engine,
        repository=qa_requests,
    )
    qa_api = qa_algorithms or DefaultQAApiAlgorithms()
    image_import = ImageImportService(
        data_root=data_root,
        repository=ContentRepository(engine),
        storage=AssetStorageService(data_root, engine),
    )

    @blueprint.before_request
    def require_insight_access() -> None:
        public_access.require_feature("insight")

    @blueprint.errorhandler(InsightNotFound)
    def not_found(error: InsightNotFound):
        return _error("not_found", str(error), 404)

    @blueprint.errorhandler(InsightLocked)
    @blueprint.errorhandler(ContentLocked)
    def locked(error: InsightLocked | ContentLocked):
        return _error("resource_locked", str(error), 423)

    @blueprint.errorhandler(InsightConflict)
    @blueprint.errorhandler(JobConflict)
    @blueprint.errorhandler(ContentConflict)
    def conflict(error: Exception):
        return _error("revision_conflict", str(error), 409)

    @blueprint.errorhandler(ValueError)
    def validation(error: ValueError):
        return _error("validation_error", str(error), 422)

    @blueprint.get("/bootstrap")
    def bootstrap() -> Response:
        return jsonify(repository.bootstrap())

    @blueprint.get("/books/<book_id>/chapters")
    def chapters(book_id: str) -> Response:
        return jsonify(repository.list_chapters(book_id))

    @blueprint.get("/books/<book_id>/pages")
    def pages(book_id: str) -> Response:
        return jsonify(
            repository.list_pages(
                book_id=book_id,
                chapter_id=_optional_query_string("chapterId"),
                after=_integer_value(
                    request.args.get("cursor", "0"),
                    "cursor",
                    minimum=0,
                ),
                limit=_integer_value(
                    request.args.get("limit", "100"),
                    "limit",
                    minimum=1,
                    maximum=200,
                ),
            )
        )

    @blueprint.get("/books/<book_id>/recent-page-analyses")
    def recent_page_analyses(book_id: str) -> Response:
        return jsonify(
            repository.list_recent_page_analyses(
                book_id=book_id,
                limit=_integer_value(
                    request.args.get("limit", "5"),
                    "limit",
                    minimum=1,
                    maximum=20,
                ),
            )
        )

    @blueprint.get("/pages/<page_id>")
    def page_detail(page_id: str) -> Response:
        return jsonify(
            repository.page_detail(
                page_id=page_id,
                run_id=_optional_query_string("runId"),
            )
        )

    @blueprint.get("/runs/<run_id>")
    def run_detail(run_id: str) -> Response:
        return jsonify(repository.get_run(run_id))

    @blueprint.get("/books/<book_id>/analysis-draft")
    def get_analysis_draft(book_id: str) -> Response:
        return jsonify(drafts.status(book_id, _optional_query_string("pages")))

    @blueprint.post("/books/<book_id>/analysis-draft")
    def begin_analysis_draft(book_id: str) -> Response:
        body = _json_body(allowed_keys={"scope", "chapterIds", "pageNumbers"}, optional=True)
        return jsonify(drafts.write(book_id, "begin", body, _require_idempotency_key()))

    @blueprint.post("/books/<book_id>/analysis-draft/recover")
    def recover_analysis_draft(book_id: str) -> Response:
        body = _json_body(allowed_keys={"runId", "baseRevision"})
        return jsonify(drafts.write(book_id, "recover", body, _require_idempotency_key()))

    @blueprint.put("/books/<book_id>/analysis-draft")
    def save_analysis_pages(book_id: str) -> Response:
        body = _json_body(allowed_keys={"runId", "baseRevision", "pages"})
        return jsonify(drafts.write(book_id, "save", body, _require_idempotency_key()))

    @blueprint.post("/books/<book_id>/analysis-draft/publish")
    def publish_analysis_draft(book_id: str) -> Response:
        body = _json_body(allowed_keys={
            "runId", "baseRevision", "story_summary", "no_spoiler", "events", "characters",
            "sections", "plot_arcs", "plot_threads",
        })
        return jsonify(drafts.write(book_id, "publish", body, _require_idempotency_key()))

    @blueprint.delete("/books/<book_id>/analysis-draft")
    def discard_analysis_draft(book_id: str) -> Response:
        body = _json_body(allowed_keys={"runId", "baseRevision"})
        return jsonify(drafts.write(book_id, "discard", body, _require_idempotency_key()))

    @blueprint.post("/analysis-jobs")
    def create_analysis_job():
        result = commands.create_analysis_job(
            command=_json_body(
                allowed_keys={
                    "bookId",
                    "scope",
                    "chapterIds",
                    "pageIds",
                }
            ),
            idempotency_key=_require_idempotency_key(),
        )
        return jsonify(result), 202

    @blueprint.get("/artifacts/overviews")
    def list_overviews() -> Response:
        book_id = _required_query_string("bookId")
        return jsonify(repository.list_overview_templates(book_id))

    @blueprint.get("/artifacts/overviews/<template>")
    def get_overview(template: str) -> Response:
        book_id = _required_query_string("bookId")
        artifact = derived.get_artifact(
            book_id=book_id,
            kind="overview",
            template=template,
        )
        if artifact is None:
            raise InsightNotFound("overview not found")
        return jsonify(artifact)

    @blueprint.post("/artifacts/overviews/<template>")
    def rebuild_overview(template: str):
        body = _json_body(allowed_keys={"bookId"})
        return (
            jsonify(
                derived_commands.create_job(
                    book_id=_required_string(body, "bookId"),
                    kind="overview",
                    template=template,
                    idempotency_key=_require_idempotency_key(),
                )
            ),
            202,
        )

    @blueprint.get("/timeline")
    def get_timeline() -> Response:
        book_id = _required_query_string("bookId")
        timeline = derived.get_timeline(
            book_id=book_id,
            event_after=_integer_value(
                request.args.get("eventCursor", "0"),
                "eventCursor",
                minimum=0,
            ),
            event_limit=_integer_value(
                request.args.get("eventLimit", "100"),
                "eventLimit",
                minimum=1,
                maximum=200,
            ),
            character_after=_optional_query_string("characterCursor"),
            character_limit=_integer_value(
                request.args.get("characterLimit", "100"),
                "characterLimit",
                minimum=1,
                maximum=200,
            ),
        )
        if timeline is None:
            raise InsightNotFound("timeline not found")
        return jsonify(timeline)

    @blueprint.post("/timeline")
    def rebuild_timeline():
        body = _json_body(allowed_keys={"bookId"})
        return (
            jsonify(
                derived_commands.create_job(
                    book_id=_required_string(body, "bookId"),
                    kind="timeline",
                    template="default",
                    idempotency_key=_require_idempotency_key(),
                )
            ),
            202,
        )

    @blueprint.post("/books/<book_id>/compressed-context/rebuild")
    def rebuild_compressed_context(book_id: str):
        _json_body(allowed_keys=set())
        return (
            jsonify(
                derived_commands.create_job(
                    book_id=book_id,
                    kind="compressed_context",
                    template="default",
                    idempotency_key=_require_idempotency_key(),
                )
            ),
            202,
        )

    @blueprint.post("/books/<book_id>/vector-rebuild")
    def rebuild_vectors(book_id: str):
        _json_body(allowed_keys=set())
        return (
            jsonify(
                derived_commands.create_job(
                    book_id=book_id,
                    kind="vector",
                    template="default",
                    idempotency_key=_require_idempotency_key(),
                )
            ),
            202,
        )

    @blueprint.get("/qa/status")
    def qa_status() -> Response:
        book_id = _required_query_string("bookId")
        return jsonify(
            derived.qa_status(
                book_id=book_id,
                mode=_query_choice(
                    "mode",
                    allowed={"exact", "global"},
                    default="exact",
                ),
            )
        )

    @blueprint.post("/books/<book_id>/qa")
    def ask_question(book_id: str) -> Response:
        handle = qa_commands.create(
            book_id=book_id,
            command=_json_body(
                allowed_keys={
                    "question",
                    "mode",
                    "topK",
                    "threshold",
                    "useParentChild",
                    "useReasoning",
                    "useReranker",
                }
            ),
        )
        cancelled = threading.Event()

        @stream_with_context
        def generate():
            try:
                yield _qa_sse(
                    "status",
                    {
                        "requestId": handle.request_id,
                        "status": "retrieving",
                    },
                )
                heartbeat_at = time.monotonic() + 15
                while True:
                    state = qa_requests.poll(
                        request_id=handle.request_id,
                        connection_token=handle.connection_token,
                    )
                    status = state["status"]
                    if status == "completed":
                        break
                    if status in {"failed", "cancelled"}:
                        result = state["result"]
                        if status == "failed":
                            if (
                                not isinstance(result, Mapping)
                                or set(result) != {"error"}
                                or not isinstance(result["error"], Mapping)
                                or set(result["error"]) != {"code", "message"}
                                or not all(
                                    isinstance(result["error"][field], str)
                                    and result["error"][field]
                                    for field in ("code", "message")
                                )
                            ):
                                raise QAConflict(
                                    "stored QA failure result is invalid"
                                )
                            error = dict(result["error"])
                        else:
                            error = {
                                "code": "QA_RETRIEVAL_CANCELLED",
                                "message": "问答检索已取消",
                            }
                        yield _qa_sse(
                            "error",
                            error,
                        )
                        return
                    now = time.monotonic()
                    if now >= heartbeat_at:
                        qa_requests.touch_connection(
                            request_id=handle.request_id,
                            connection_token=handle.connection_token,
                        )
                        yield ": heartbeat\n\n"
                        heartbeat_at = now + 15
                    time.sleep(0.1)
                result = qa_requests.consume(
                    request_id=handle.request_id,
                    connection_token=handle.connection_token,
                )
                candidates = select_candidates(
                    validate_retrieval_candidates(result),
                    threshold=handle.options["threshold"],
                    top_k=handle.options["topK"] * 4,
                )
                config: Mapping[str, Any] = {}
                if candidates:
                    should_rerank = (
                        handle.options["useReranker"]
                        and len(candidates) > 1
                    )
                    config = qa_commands.materialize_api_config(
                        handle.config,
                        include_reranker=should_rerank,
                    )
                    if should_rerank:
                        candidates = [
                            dict(value)
                            for value in qa_api.rerank(
                                question=handle.question,
                                candidates=candidates,
                                top_k=handle.options["topK"],
                                config=config,
                            )
                        ]
                    else:
                        candidates = candidates[: handle.options["topK"]]
                citations = citations_for(candidates)
                yield _qa_sse(
                    "context",
                    {
                        "mode": handle.options["mode"],
                        "citations": citations,
                    },
                )
                if not candidates:
                    yield _qa_sse(
                        "chunk",
                        {
                            "text": (
                                "没有找到满足当前相关性阈值的漫画内容，"
                                "请降低阈值或换一种问法。"
                            )
                        },
                    )
                else:
                    answer_started_at = time.monotonic()
                    with user_log_context(
                        operation_id=handle.request_id,
                        step_kind="insight_qa_answer",
                    ):
                        log_step_started()
                        log_result(
                            "漫画问答输入",
                            (
                                f"问题：{handle.question}",
                                f"参考资料：{len(candidates)} 条",
                            ),
                        )
                        answer_emitted = False
                        try:
                            for chunk in qa_api.stream_answer(
                                question=handle.question,
                                candidates=candidates,
                                config=config,
                                cancelled=cancelled,
                            ):
                                if chunk:
                                    answer_emitted = True
                                    yield _qa_sse("chunk", {"text": chunk})
                                else:
                                    yield ": heartbeat\n\n"
                            if not answer_emitted:
                                raise QAConflict(
                                    "QA provider returned an empty answer"
                                )
                        except Exception as exc:
                            log_step_failed(
                                exc,
                                duration=time.monotonic() - answer_started_at,
                            )
                            raise
                        log_step_finished(
                            duration=time.monotonic() - answer_started_at,
                        )
                yield _qa_sse("done", {})
            except GeneratorExit:
                raise
            except Exception as exc:
                yield _qa_sse(
                    "error",
                    {
                        "code": "QA_FAILED",
                        "message": redact_sensitive_text(exc),
                    },
                )
            finally:
                cancelled.set()
                qa_requests.close(
                    request_id=handle.request_id,
                    connection_token=handle.connection_token,
                )

        response = Response(
            generate(),
            content_type="text/event-stream; charset=utf-8",
        )
        response.headers["Cache-Control"] = "no-cache, no-transform"
        response.headers["X-Accel-Buffering"] = "no"
        return response

    @blueprint.get("/pages/<page_id>/export")
    def export_page(page_id: str) -> Response:
        detail = repository.page_detail(page_id=page_id)
        if detail["analysis"] is None:
            raise InsightNotFound("page has no published analysis")
        output_format = request.args.get("format", "markdown")
        if output_format == "json":
            body = json.dumps(
                detail["analysis"],
                ensure_ascii=False,
                indent=2,
            )
            mime = "application/json; charset=utf-8"
            extension = "json"
        elif output_format == "markdown":
            analysis = detail["analysis"]
            events = "\n".join(
                f"- [{event['importance']}] {event['summary']}"
                for event in analysis["key_events"]
            )
            warnings = "\n".join(
                f"- {warning['code']}: {warning['message']}"
                for warning in analysis["warnings"]
            )
            body = (
                f"# 第 {detail['displayPageNumber']} 页\n\n"
                f"## 页面摘要\n\n{analysis['page_summary']}\n\n"
                f"## 关键事件\n\n{events or '- 无'}\n\n"
                f"## 连续性说明\n\n"
                f"{analysis['continuity_notes'] or '无'}\n\n"
                f"## 警告\n\n{warnings or '- 无'}\n"
            )
            mime = "text/markdown; charset=utf-8"
            extension = "md"
        else:
            raise ValueError("format must be markdown or json")
        response = Response(body, content_type=mime)
        response.headers["Content-Disposition"] = (
            f'attachment; filename="page-{detail["displayPageNumber"]}.{extension}"'
        )
        return response

    @blueprint.get("/books/<book_id>/export/current")
    def export_current(book_id: str) -> Response:
        template = _required_query_string("template")
        artifact = derived.get_artifact(
            book_id=book_id,
            kind="overview",
            template=template,
        )
        if artifact is None:
            raise InsightNotFound("overview not found")
        body, mime, filename = build_current_export(
            artifact,
            output_format=_query_choice(
                "format",
                allowed={"markdown", "json"},
                default="markdown",
            ),
        )
        response = Response(body, content_type=mime)
        response.headers["Content-Disposition"] = (
            f'attachment; filename="{filename}"'
        )
        return response

    @blueprint.post("/books/<book_id>/exports")
    def export_all(book_id: str):
        _json_body(allowed_keys=set())
        return (
            jsonify(
                export_commands.create_export_job(
                    book_id=book_id,
                    idempotency_key=_require_idempotency_key(),
                )
            ),
            202,
        )

    @blueprint.get("/notes")
    def list_notes() -> Response:
        book_id = _required_query_string("bookId")
        return jsonify(
            repository.list_notes(
                book_id=book_id,
                cursor=_optional_query_string("cursor"),
                limit=_integer_value(
                    request.args.get("limit", "50"),
                    "limit",
                    minimum=1,
                    maximum=200,
                ),
                kind=_query_choice(
                    "kind",
                    allowed={"text", "qa"},
                    default=None,
                ),
                include_content=_detail_requested(),
            )
        )

    @blueprint.get("/notes/<note_id>")
    def get_note(note_id: str) -> Response:
        return jsonify(repository.get_note(note_id=note_id))

    @blueprint.post("/notes")
    def create_note():
        idempotency_key = _require_idempotency_key()
        body = _json_body(
            allowed_keys={
                "bookId",
                "title",
                "content",
                "citations",
                "kind",
                "tags",
                "question",
                "comment",
            }
        )
        return (
            jsonify(
                repository.create_note(
                    idempotency_key=idempotency_key,
                    book_id=_required_string(body, "bookId"),
                    title=_required_string(body, "title"),
                    content=_required_text(body, "content"),
                    citations=_citations(body, required=True),
                    kind=_body_choice(
                        body,
                        "kind",
                        allowed={"text", "qa"},
                    ),
                    tags=_string_list(body, "tags", required=True),
                    question=_nullable_text(body, "question"),
                    comment=_nullable_text(body, "comment"),
                )
            ),
            201,
        )

    @blueprint.patch("/notes/<note_id>")
    def update_note(note_id: str) -> Response:
        idempotency_key = _require_idempotency_key()
        body = _json_body(
            allowed_keys={
                "baseRevision",
                "title",
                "content",
                "citations",
                "kind",
                "tags",
                "question",
                "comment",
            }
        )
        return jsonify(
            repository.update_note(
                idempotency_key=idempotency_key,
                note_id=note_id,
                base_revision=_required_integer(
                    body,
                    "baseRevision",
                    minimum=1,
                ),
                title=_required_string(body, "title"),
                content=_required_text(body, "content"),
                citations=_citations(body, required=True),
                kind=_body_choice(
                    body,
                    "kind",
                    allowed={"text", "qa"},
                ),
                tags=_string_list(body, "tags", required=True),
                question=_nullable_text(body, "question"),
                comment=_nullable_text(body, "comment"),
            )
        )

    @blueprint.delete("/notes/<note_id>")
    def delete_note(note_id: str) -> Response:
        idempotency_key = _require_idempotency_key()
        base_revision = _base_revision()
        repository.delete_note(
            idempotency_key=idempotency_key,
            note_id=note_id,
            base_revision=base_revision,
        )
        return jsonify({"deleted": True})

    @blueprint.get("/books/<book_id>/continuation")
    def continuation_state(book_id: str) -> Response:
        return jsonify(continuation.bootstrap(book_id=book_id))

    @blueprint.post("/books/<book_id>/continuation/next")
    def start_next_continuation_episode(book_id: str):
        body = _json_body(allowed_keys={"projectId", "baseRevision"})
        return jsonify(continuation.start_next_episode(
            book_id=book_id,
            expected_project_id=_required_string(body, "projectId") if "projectId" in body else None,
            base_revision=_required_integer(body, "baseRevision", minimum=1),
            idempotency_key=_require_idempotency_key(),
        )), 201

    @blueprint.post("/books/<book_id>/continuation/sync-analysis")
    def sync_continuation_analysis(book_id: str) -> Response:
        idempotency_key = _require_idempotency_key()
        body = _json_body(allowed_keys={"projectId", "baseRevision"})
        return jsonify(
            continuation.sync_latest(
                idempotency_key=idempotency_key,
                book_id=book_id,
                expected_project_id=_required_string(body, "projectId") if body else None,
                base_revision=_required_integer(body, "baseRevision", minimum=1) if body else None,
            )
        )

    @blueprint.put("/books/<book_id>/continuation/reading")
    def save_continuation_reading(book_id: str) -> Response:
        return jsonify(continuation.save_reading(
            book_id=book_id,
            body=_json_body(allowed_keys={"projectId", "baseRevision", "pages", "sections", "characters"}),
            idempotency_key=_require_idempotency_key(),
        ))

    @blueprint.get("/continuation/projects/<project_id>/source")
    def continuation_source(project_id: str) -> Response:
        return jsonify(continuation.story_source(project_id=project_id))

    @blueprint.patch("/continuation/projects/<project_id>")
    def update_continuation_project(project_id: str) -> Response:
        idempotency_key = _require_idempotency_key()
        body = _json_body(allowed_keys={"baseRevision", "config", "scriptAlternatives", "seriesNotes"})
        config = body.get("config")
        if not isinstance(config, dict):
            raise ValueError("config must be an object")
        if "scriptAlternatives" in body and not isinstance(body["scriptAlternatives"], list):
            raise ValueError("scriptAlternatives must be an array")
        if "seriesNotes" in body and not isinstance(body["seriesNotes"], str):
            raise ValueError("seriesNotes must be a string")
        return jsonify(
            continuation.update_project(
                idempotency_key=idempotency_key,
                project_id=project_id,
                base_revision=_required_integer(
                    body,
                    "baseRevision",
                    minimum=1,
                ),
                config=config,
                script_alternatives=body.get("scriptAlternatives"),
                series_notes=body.get("seriesNotes"),
            )
        )

    @blueprint.put("/continuation/projects/<project_id>/references")
    def set_continuation_references(project_id: str) -> Response:
        idempotency_key = _require_idempotency_key()
        body = _json_body(allowed_keys={"baseRevision", "assetIds", "sceneReferences"})
        asset_ids = _string_list(body, "assetIds", required=True)
        if "sceneReferences" in body and not isinstance(body["sceneReferences"], list):
            raise ValueError("sceneReferences must be an array")
        return jsonify(
            continuation.set_project_references(
                idempotency_key=idempotency_key,
                project_id=project_id,
                base_revision=_required_integer(
                    body,
                    "baseRevision",
                    minimum=1,
                ),
                asset_ids=asset_ids,
                scene_refs=body.get("sceneReferences"),
            )
        )

    @blueprint.post("/continuation/projects/<project_id>/characters")
    def create_continuation_character(project_id: str):
        idempotency_key = _require_idempotency_key()
        body = _json_body(
            allowed_keys={"name", "aliases", "enabled", "payload"}
        )
        payload = body.get("payload")
        if not isinstance(payload, dict):
            raise ValueError("payload must be an object")
        return (
            jsonify(
                continuation.create_character(
                    idempotency_key=idempotency_key,
                    project_id=project_id,
                    name=_required_string(body, "name"),
                    aliases=_string_list(body, "aliases", required=True),
                    enabled=_required_boolean(body, "enabled"),
                    payload=payload,
                )
            ),
            201,
        )

    @blueprint.patch("/continuation/characters/<character_id>")
    def update_continuation_character(character_id: str) -> Response:
        idempotency_key = _require_idempotency_key()
        body = _json_body(
            allowed_keys={
                "baseRevision",
                "name",
                "aliases",
                "enabled",
                "payload",
            }
        )
        payload = body.get("payload")
        if not isinstance(payload, dict):
            raise ValueError("payload must be an object")
        return jsonify(
            continuation.update_character(
                idempotency_key=idempotency_key,
                character_id=character_id,
                base_revision=_required_integer(
                    body,
                    "baseRevision",
                    minimum=1,
                ),
                name=_required_string(body, "name"),
                aliases=_string_list(body, "aliases", required=True),
                enabled=_required_boolean(body, "enabled"),
                payload=payload,
            )
        )

    @blueprint.delete("/continuation/characters/<character_id>")
    def delete_continuation_character(character_id: str) -> Response:
        idempotency_key = _require_idempotency_key()
        continuation.delete_character(
            idempotency_key=idempotency_key,
            character_id=character_id,
            base_revision=_base_revision(),
        )
        return jsonify({"deleted": True})

    @blueprint.post("/continuation/characters/<character_id>/forms")
    def create_continuation_form(character_id: str):
        idempotency_key = _require_idempotency_key()
        body = _json_body(allowed_keys={"name", "payload"})
        payload = body.get("payload")
        if not isinstance(payload, dict):
            raise ValueError("payload must be an object")
        return (
            jsonify(
                continuation.create_form(
                    idempotency_key=idempotency_key,
                    character_id=character_id,
                    name=_required_string(body, "name"),
                    payload=payload,
                )
            ),
            201,
        )

    @blueprint.get("/continuation/projects/<project_id>/forms")
    def list_continuation_forms(project_id: str) -> Response:
        return jsonify(
            continuation.list_forms(
                project_id=project_id,
                cursor=_integer_value(
                    request.args.get("cursor", "0"),
                    "cursor",
                    minimum=0,
                ),
                limit=_integer_value(
                    request.args.get("limit", "50"),
                    "limit",
                    minimum=1,
                    maximum=200,
                ),
            )
        )

    @blueprint.patch("/continuation/forms/<form_id>")
    def update_continuation_form(form_id: str) -> Response:
        idempotency_key = _require_idempotency_key()
        body = _json_body(
            allowed_keys={"baseRevision", "name", "payload"}
        )
        payload = body.get("payload")
        if not isinstance(payload, dict):
            raise ValueError("payload must be an object")
        return jsonify(
            continuation.update_form(
                idempotency_key=idempotency_key,
                form_id=form_id,
                base_revision=_required_integer(
                    body,
                    "baseRevision",
                    minimum=1,
                ),
                name=_required_string(body, "name"),
                payload=payload,
            )
        )

    @blueprint.delete("/continuation/forms/<form_id>")
    def delete_continuation_form(form_id: str) -> Response:
        idempotency_key = _require_idempotency_key()
        continuation.delete_form(
            idempotency_key=idempotency_key,
            form_id=form_id,
            base_revision=_base_revision(),
        )
        return jsonify({"deleted": True})

    @blueprint.post("/continuation/forms/<form_id>/reference")
    def upload_continuation_reference(form_id: str) -> Response:
        return _upload_form_image(form_id, as_version=False)

    @blueprint.post("/continuation/forms/<form_id>/image-versions")
    def import_continuation_form_image(form_id: str) -> Response:
        return _upload_form_image(form_id, as_version=True)

    def _upload_form_image(form_id: str, *, as_version: bool) -> Response:
        idempotency_key = _require_idempotency_key()
        _validate_multipart_fields(
            allowed_form_keys={"baseRevision"},
            allowed_file_keys={"file"},
        )
        upload = request.files.get("file")
        if upload is None:
            raise ValueError("file is required")
        base_revision = _multipart_revision()
        content_checksum = _stream_sha256(upload.stream)
        replay = continuation.replay_form_reference_upload(
            idempotency_key=idempotency_key,
            form_id=form_id,
            base_revision=base_revision,
            content_checksum=content_checksum,
            as_version=as_version,
        )
        if replay is not None:
            return jsonify(replay)
        source, thumbnail = image_import.publish_standalone_image(
            upload.stream
        )
        return jsonify(
            continuation.bind_form_reference(
                idempotency_key=idempotency_key,
                form_id=form_id,
                base_revision=base_revision,
                asset_id=source.id,
                thumbnail_asset_id=thumbnail.id,
                content_checksum=content_checksum,
                as_version=as_version,
            )
        )

    @blueprint.delete("/continuation/forms/<form_id>/reference")
    def delete_continuation_reference(form_id: str) -> Response:
        idempotency_key = _require_idempotency_key()
        return jsonify(
            continuation.bind_form_reference(
                idempotency_key=idempotency_key,
                form_id=form_id,
                base_revision=_base_revision(),
                asset_id=None,
                thumbnail_asset_id=None,
            )
        )

    @blueprint.post(
        "/continuation/forms/<form_id>/image-versions/<int:version>/adopt"
    )
    def adopt_continuation_character_sheet(
        form_id: str,
        version: int,
    ) -> Response:
        idempotency_key = _require_idempotency_key()
        body = _json_body(allowed_keys={"baseRevision"})
        return jsonify(
            continuation.adopt_form_image(
                idempotency_key=idempotency_key,
                form_id=form_id,
                version=version,
                base_revision=_required_integer(
                    body,
                    "baseRevision",
                    minimum=1,
                ),
            )
        )

    @blueprint.post("/books/<book_id>/continuation/typesetting")
    def open_continuation_typesetting(book_id: str) -> Response:
        body = _json_body(allowed_keys={"page", "episode"})
        public_access.require_feature("editMode")
        public_access.require_feature("translation")
        page = _required_integer(body, "page", minimum=1) if "page" in body else None
        episode = _required_integer(body, "episode", minimum=1) if "episode" in body else None
        return jsonify(open_typesetting_chapter(engine, data_root, book_id, page_ordinal=page, episode=episode))

    @blueprint.post("/books/<book_id>/continuation/jobs")
    def create_continuation_job(book_id: str):
        continuation_commands = ContinuationCommandService(engine, expected_project_id=_optional_query_string("projectId"))
        body = _json_body(
            allowed_keys={"kind", "ordinals", "format", "formId", "redraw", "version", "compositionGuide", "artDirection"}
        )
        kind = _required_string(body, "kind")
        idempotency_key = _require_idempotency_key()
        ordinals = _optional_ordinals(body)
        if kind == "script":
            _require_exact_keys(body, {"kind"})
            result = continuation_commands.create_script_job(
                book_id=book_id,
                idempotency_key=idempotency_key,
            )
        elif kind == "chapter":
            _require_exact_keys(body, {"kind"})
            result = continuation_commands.create_chapter_job(book_id=book_id, idempotency_key=idempotency_key)
        elif kind == "pages":
            _require_exact_keys(body, {"kind", "ordinals"})
            result = continuation_commands.create_pages_job(
                book_id=book_id,
                ordinals=ordinals,
                idempotency_key=idempotency_key,
            )
        elif kind == "images":
            _require_exact_keys(body, {"kind", "ordinals", "redraw", "compositionGuide", "artDirection"})
            if "redraw" in body and not isinstance(body["redraw"], Mapping):
                raise ValueError("redraw must contain the selected region, instruction and version")
            if "redraw" in body and "artDirection" in body:
                raise ValueError("局部重绘请将画法写在 redraw.instruction 中")
            composition_guide = body.get("compositionGuide", True)
            if type(composition_guide) is not bool:
                raise ValueError("compositionGuide must be a boolean")
            result = continuation_commands.create_images_job(
                book_id=book_id,
                ordinals=ordinals,
                redraw=body.get("redraw"),
                composition_guide=composition_guide,
                art_direction=_required_string(body, "artDirection") if "artDirection" in body else "",
                idempotency_key=idempotency_key,
            )
        elif kind == "references":
            _require_exact_keys(body, {"kind"})
            result = continuation_commands.create_reference_job(
                book_id=book_id, idempotency_key=idempotency_key,
            )
        elif kind == "review":
            _require_exact_keys(body, {"kind", "ordinals", "version"})
            result = continuation_commands.create_review_job(
                book_id=book_id, ordinals=ordinals,
                version=_required_integer(body, "version", minimum=1) if "version" in body else None,
                idempotency_key=idempotency_key,
            )
        elif kind == "repair":
            _require_exact_keys(body, {"kind", "ordinals"})
            result = continuation_commands.create_images_job(
                book_id=book_id, ordinals=ordinals, idempotency_key=idempotency_key, review_fixes=True,
            )
        elif kind == "export":
            _require_exact_keys(body, {"kind", "format"})
            result = continuation_commands.create_export_job(
                book_id=book_id,
                output_format=_required_string(body, "format"),
                idempotency_key=idempotency_key,
                data_root=data_root,
            )
        elif kind == "character_sheet":
            _require_exact_keys(body, {"kind", "formId"})
            result = continuation_commands.create_character_sheet_job(
                book_id=book_id,
                form_id=_required_string(body, "formId"),
                idempotency_key=idempotency_key,
            )
        else:
            raise ValueError("unsupported continuation job kind")
        return jsonify(result), 202

    @blueprint.patch("/continuation/projects/<project_id>/script")
    def update_continuation_script(project_id: str) -> Response:
        idempotency_key = _require_idempotency_key()
        body = _json_body(allowed_keys={"baseRevision", "content"})
        return jsonify(
            continuation.update_script(
                idempotency_key=idempotency_key,
                project_id=project_id,
                base_revision=_required_integer(
                    body,
                    "baseRevision",
                    minimum=0,
                ),
                content=_required_string(body, "content"),
            )
        )

    @blueprint.post("/continuation/projects/<project_id>/storyboards")
    def create_continuation_storyboards(project_id: str) -> Response:
        idempotency_key = _require_idempotency_key()
        body = _json_body(allowed_keys={"baseRevision", "scriptRevision", "pages"})
        return jsonify(continuation.create_storyboards(
            project_id=project_id, idempotency_key=idempotency_key,
            base_revision=_required_integer(body, "baseRevision", minimum=1),
            script_revision=_required_integer(body, "scriptRevision", minimum=1),
            pages=body.get("pages"),
        )), 201

    @blueprint.patch("/continuation/pages/<page_id>")
    def update_continuation_page(page_id: str) -> Response:
        idempotency_key = _require_idempotency_key()
        body = _json_body(allowed_keys={"baseRevision", "payload"})
        payload = body.get("payload")
        if not isinstance(payload, dict):
            raise ValueError("payload must be an object")
        return jsonify(
            continuation.update_page(
                idempotency_key=idempotency_key,
                page_id=page_id,
                base_revision=_required_integer(
                    body,
                    "baseRevision",
                    minimum=1,
                ),
                payload=payload,
            )
        )

    @blueprint.post("/continuation/pages/<page_id>/image-versions")
    def import_continuation_image(page_id: str) -> Response:
        key = _require_idempotency_key()
        _validate_multipart_fields(allowed_form_keys={"baseRevision", "box", "version"}, allowed_file_keys={"file"})
        upload = request.files.get("file")
        if upload is None:
            raise ValueError("file is required")
        return jsonify(continuation.import_page_image(
            page_id=page_id, base_revision=_multipart_revision(), idempotency_key=key,
            box=artwork_box(json.loads(request.form["box"])) if "box" in request.form else None,
            version=_integer_value(request.form["version"], "version", minimum=1) if "version" in request.form else None,
            importer=image_import, upload=upload.stream, content_checksum=_stream_sha256(upload.stream),
        ))

    @blueprint.post(
        "/continuation/pages/<page_id>/image-versions/<int:version>/activate"
    )
    def activate_continuation_image(
        page_id: str,
        version: int,
    ) -> Response:
        idempotency_key = _require_idempotency_key()
        body = _json_body(allowed_keys={"baseRevision"})
        return jsonify(
            continuation.switch_image_version(
                idempotency_key=idempotency_key,
                continuation_page_id=page_id,
                version=version,
                base_revision=_required_integer(body, "baseRevision", minimum=1) if "baseRevision" in body else None,
            )
        )

    @blueprint.delete("/books/<book_id>/continuation")
    def clear_continuation(book_id: str) -> Response:
        idempotency_key = _require_idempotency_key()
        continuation.clear(
            idempotency_key=idempotency_key,
            book_id=book_id,
            expected_project_id=_optional_query_string("projectId"),
            base_revision=_base_revision() if "baseRevision" in request.args else None,
        )
        return jsonify({"deleted": True})

    return blueprint


def _base_revision() -> int:
    value = request.args.get("baseRevision")
    if value is None:
        raise ValueError("baseRevision is required")
    return _integer_value(value, "baseRevision", minimum=1)


def _required_query_string(name: str) -> str:
    value = request.args.get(name)
    if (
        value is None
        or not value
        or value != value.strip()
    ):
        raise ValueError(f"{name} is required")
    return value


def _optional_query_string(name: str) -> str | None:
    value = request.args.get(name)
    if value is None:
        return None
    if not value or value != value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value


def _query_choice(
    name: str,
    *,
    allowed: set[str],
    default: str | None,
) -> str | None:
    value = request.args.get(name)
    if value is None:
        return default
    if value not in allowed:
        raise ValueError(
            f"{name} must be one of: {', '.join(sorted(allowed))}"
        )
    return value


def _detail_requested() -> bool:
    value = request.args.get("detail")
    if value is None:
        return False
    if value != "1":
        raise ValueError("detail must be 1")
    return True


def _required_text(body: Mapping[str, Any], key: str) -> str:
    if key not in body or not isinstance(body[key], str):
        raise ValueError(f"{key} must be a string")
    return body[key]


def _body_choice(
    body: Mapping[str, Any],
    key: str,
    *,
    allowed: set[str],
) -> str:
    value = body.get(key)
    if not isinstance(value, str) or value not in allowed:
        raise ValueError(
            f"{key} must be one of: {', '.join(sorted(allowed))}"
        )
    return value


def _citations(
    body: dict[str, Any],
    *,
    required: bool = False,
) -> list[dict[str, Any]]:
    if required and "citations" not in body:
        raise ValueError("citations is required")
    citations = body.get("citations", [])
    if not isinstance(citations, list):
        raise ValueError("citations must be an array")
    result: list[dict[str, Any]] = []
    for citation in citations:
        if not isinstance(citation, dict):
            raise ValueError("every citation must be an object")
        unknown = set(citation) - {"pageId", "excerpt", "score"}
        if unknown:
            raise ValueError(
                "citation has unknown fields: " + ", ".join(sorted(unknown))
            )
        if not isinstance(citation.get("pageId"), str) or not citation["pageId"]:
            raise ValueError("every citation requires pageId")
        if "excerpt" in citation and not isinstance(citation["excerpt"], str):
            raise ValueError("citation excerpt must be a string")
        score = citation.get("score")
        if score is not None and (
            isinstance(score, bool)
            or not isinstance(score, (int, float))
            or not math.isfinite(score)
        ):
            raise ValueError("citation score must be a finite number or null")
        result.append(dict(citation))
    return result


def _string_list(
    body: dict[str, Any],
    key: str,
    *,
    required: bool = False,
) -> list[str]:
    if required and key not in body:
        raise ValueError(f"{key} is required")
    value = body.get(key, [])
    if not isinstance(value, list) or not all(
        isinstance(item, str) for item in value
    ):
        raise ValueError(f"{key} must be a string array")
    return value


def _optional_ordinals(body: Mapping[str, Any]) -> list[int] | None:
    if "ordinals" not in body:
        return None
    value = body["ordinals"]
    if (
        not isinstance(value, list)
        or not value
        or any(isinstance(item, bool) or not isinstance(item, int) for item in value)
        or any(item < 1 for item in value)
        or len(set(value)) != len(value)
    ):
        raise ValueError(
            "ordinals must be a non-empty array of unique positive integers"
        )
    return value


def _require_exact_keys(body: Mapping[str, Any], allowed: set[str]) -> None:
    unexpected = set(body) - allowed
    if unexpected:
        raise ValueError(
            "fields are not valid for this continuation job kind: "
            + ", ".join(sorted(unexpected))
        )


def _multipart_revision() -> int:
    value = request.form.get("baseRevision")
    if value is None:
        raise ValueError("baseRevision is required")
    return _integer_value(value, "baseRevision", minimum=1)


def _stream_sha256(stream: Any) -> str:
    try:
        stream.seek(0)
    except (AttributeError, OSError) as exc:
        raise ValueError("uploaded file stream must be seekable") from exc
    digest = hashlib.sha256()
    try:
        while True:
            chunk = stream.read(1024 * 1024)
            if not chunk:
                break
            if not isinstance(chunk, bytes):
                raise ValueError("uploaded file stream must return bytes")
            digest.update(chunk)
    finally:
        try:
            stream.seek(0)
        except (AttributeError, OSError) as exc:
            raise ValueError("uploaded file stream must be seekable") from exc
    return digest.hexdigest()


def _nullable_text(body: Mapping[str, Any], key: str) -> str | None:
    if key not in body:
        raise ValueError(f"{key} is required")
    value = body[key]
    if value is not None and (
        not isinstance(value, str)
        or not value
        or value != value.strip()
    ):
        raise ValueError(f"{key} must be null or a trimmed non-empty string")
    return value


def _qa_sse(event: str, payload: Mapping[str, Any]) -> str:
    return (
        f"event: {event}\n"
        f"data: {json.dumps(dict(payload), ensure_ascii=False)}\n\n"
    )
