"""Versioned continuation projects and durable workflow jobs."""

from __future__ import annotations

import asyncio
from collections.abc import Mapping, Sequence
from datetime import datetime, timedelta
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import re
import tempfile
from typing import Any, BinaryIO, Protocol
import uuid
import zipfile

import httpx
from PIL import UnidentifiedImageError
from sqlalchemy import Engine, delete, func, insert, literal, select, update
from sqlalchemy.engine import Connection

from src.backend_v2.auth.ownership import effective_owner_id
from src.backend_v2.content.image_import import ImageImportService
from src.backend_v2.serialization import canonical_json as _json
from src.backend_v2.insight import book_context
from src.backend_v2.insight.continuation_artwork import (
    artwork_box, enclosing_panel_box, fit_page_image, lettering_lines, omit_panel_from_reference, paste_redraw, redraw_input,
)
from src.backend_v2.insight.continuation_composition import DEFAULT_GUIDE_SIZE, composition_panels
from src.shared.continuation_guide import figure_labels, guide_png
from src.backend_v2.insight.continuation_delivery import (
    adopted_pages, continuation_export_images, open_typesetting_chapter, typesetting_chapter, typesetting_page_path,
    typeset_dialogue, unplaced_dialogue_paths,
)
from src.backend_v2.insight.continuation_production import describe_panels, dialogue_text, page_panels, scene_references
from src.backend_v2.insight.continuation_references import (
    crop_character_reference,
    find_character_regions,
    match_cast_names,
    original_source_pages,
    scene_source_numbers,
    source_reference_pages,
)
from src.backend_v2.insight.continuation_review import MAX_REVIEW_REDRAWS, review_page
from src.backend_v2.insight.derived import (
    AnalysisInputSnapshot,
    InsightDerivedRepository,
)
from src.backend_v2.insight.repository import (
    InsightConflict,
    InsightNotFound,
    _idempotency_replay,
    _record_idempotency,
)
from src.backend_v2.insight.provider_runtime import frozen_image_gen_config
from src.backend_v2.timestamps import utcnow
from src.backend_v2.jobs.repository import (
    AttemptFence,
    JobConflict,
    JobItemSpec,
    JobQueueRepository,
    JobSpec,
)
from src.backend_v2.settings.resolver import SettingsResolver
from src.backend_v2.storage.assets import AssetStorageService
from src.backend_v2.storage.database import immediate_transaction, read_transaction
from src.backend_v2.storage.platform_repositories import SettingsRepository
from src.backend_v2.storage.schema import (
    NONTERMINAL_JOB_STATUSES,
    analysis_heads,
    analysis_page_results,
    assets,
    continuation_character_forms,
    continuation_characters,
    continuation_form_image_versions,
    continuation_image_versions,
    continuation_pages,
    continuation_project_reference_assets,
    continuation_projects,
    continuation_scripts,
    jobs,
    job_artifacts,
    page_assets,
    timeline_characters,
    timeline_versions,
)
from src.shared.openai_execution import OpenAICompatibleBusinessRetriesExhaustedError
from src.shared.user_logging import json_details, log_result


_QUALITY_MODEL_ERRORS = (httpx.HTTPError, InsightConflict, ValueError, OpenAICompatibleBusinessRetriesExhaustedError)


def _load(value: object) -> object:
    if not isinstance(value, str) or not value:
        raise ValueError("continuation JSON payload is missing")
    return json.loads(value)


def latest_continuation(book_id: str):
    return (
        select(continuation_projects).where(continuation_projects.c.book_id == book_id)
        .order_by(continuation_projects.c.episode.desc()).limit(1)
    )


class ContinuationRepository:
    def __init__(self, engine: Engine) -> None:
        self.engine = engine
        self.derived = InsightDerivedRepository(engine)

    def bootstrap(self, *, book_id: str) -> dict[str, Any]:
        with self.engine.connect() as connection:
            project = connection.execute(latest_continuation(book_id)).mappings().one_or_none()
            payload = _required_mapping_json(project["payload_json"], "continuation project") if project else {}
            draft = self._project_dto(connection, project) if project else None
            if project:
                active_run_id = connection.execute(
                    select(analysis_heads.c.active_run_id).where(
                        analysis_heads.c.book_id == book_id,
                        analysis_heads.c.page_id.is_(None),
                    )
                ).scalar_one_or_none()
            if _uses_reading(payload):
                originals = original_source_pages(connection, book_id)
                missing = [] if _reading_matches(payload["reading"], originals) else ["originals"]
                if missing:
                    # Let a new session recover the old notes without pairing them with the new pages.
                    draft["outdatedReading"] = _reading_excerpt(payload)
                else:
                    _, timeline = self._sync_source(connection, book_id, payload["sourcePage"])
                    draft["canSwitchToAnalysis"] = timeline is not None
            elif project is None:
                snapshot, timeline = self._sync_source(connection, book_id)
                active_run_id = snapshot.source_run_id if snapshot else None
                missing = _missing_prerequisites(analysis_ready=snapshot is not None, timeline=timeline)
            else:
                snapshot = self._project_snapshot_or_none(book_id=book_id, payload=payload)
                timeline = self._snapshot_timeline(
                    connection, book_id=book_id, fingerprint=snapshot.fingerprint if snapshot else None,
                    active_only=False, allow_stale=True,
                )
                missing = _missing_prerequisites(analysis_ready=snapshot is not None, timeline=timeline)
            return {
                "bookId": book_id,
                "ready": not missing,
                "activeRunId": active_run_id,
                "missing": missing,
                "project": draft,
            }

    @staticmethod
    def _source_target(connection, book_id, project_id, revision):
        """An unversioned request may create a draft, never retarget an existing one."""
        project = connection.execute(latest_continuation(book_id)).mappings().one_or_none()
        if project is None:
            if project_id is not None or revision is not None:
                raise InsightConflict("原续写工程已不存在")
        elif project_id != project["id"] or type(revision) is not int or revision != project["revision"]:
            raise InsightConflict("续写工程或话号已变更，请先重新打开并核对最新内容")
        return project

    @staticmethod
    def _create_project(connection, book_id, source, now, *, run_id=None):
        project_id = str(uuid.uuid4())
        connection.execute(insert(continuation_projects).values(
            id=project_id, owner_user_id=effective_owner_id(), book_id=book_id,
            source_run_id=run_id, revision=1, created_at=now, updated_at=now,
            payload_json=_json({
                "pageCount": 15, "styleReferencePages": 3, "direction": "", "editableDialogue": True,
                **source,
            }),
        ))
        return project_id

    @staticmethod
    def _add_source_characters(connection, project_id, characters):
        """Seed the cast without replacing user descriptions, aliases or selected appearances."""
        existing = connection.execute(select(continuation_characters.c.name, continuation_characters.c.aliases_json).where(
            continuation_characters.c.project_id == project_id,
        ))
        names, known_aliases = set(), set()
        for name, aliases_json in existing:
            names.add(name.casefold())
            known_aliases.update(alias.casefold() for alias in _load(aliases_json))
        for name, profile in characters.items():
            if name.casefold() in names or name.casefold() in known_aliases:
                continue
            aliases = profile.get("aliases", [])
            if not isinstance(aliases, list) or any(not isinstance(value, str) for value in aliases):
                raise InsightConflict("timeline character aliases are invalid")
            if any(alias.casefold() in names for alias in aliases):
                continue
            names.add(name.casefold())
            known_aliases.update(alias.casefold() for alias in aliases)
            connection.execute(insert(continuation_characters).values(
                id=str(uuid.uuid4()), project_id=project_id, name=name, aliases_json=_json(aliases),
                enabled=True, payload_json=_json(profile),
            ))

    def save_reading(self, *, book_id: str, body: dict[str, Any], idempotency_key: str) -> dict[str, Any]:
        """Bind notes to the ordered originals without publishing an analysis run or timeline."""
        sections = _reading_sections(body.get("sections"))
        characters = {}
        for name, description in _mapping(body.get("characters", {})).items():
            name, _ = _normalize_character_identity(name, [])
            if not isinstance(description, str) or not description.strip():
                raise ValueError("角色描述不能为空")
            characters[name] = {"description": description}
        through = sections[-1]["endPage"]
        pages = body.get("pages")
        if not isinstance(pages, list) or len(pages) != through:
            raise ValueError("阅读笔记必须按顺序覆盖所选原稿，末段页码应与原稿页数一致")
        now = utcnow()
        with immediate_transaction(self.engine) as connection:
            scope = f"PUT:saveContinuationReading:{book_id}"
            request_hash, replay = _idempotency_replay(
                connection, scope=scope, key=idempotency_key, payload=body, now=now,
            )
            if replay is not None:
                return replay
            originals = original_source_pages(connection, book_id)
            if pages != originals[:through]:
                raise InsightConflict("原图或页序已变更，请重新读取原稿并核对笔记")
            reading = {"sections": sections, "fingerprint": _originals_fingerprint(pages)}
            project = self._source_target(connection, book_id, body.get("projectId"), body.get("baseRevision"))
            if project is None:
                project_id = self._create_project(connection, book_id, {"reading": reading, "sourcePage": through}, now)
            else:
                project_id = project["id"]
                payload = _required_mapping_json(project["payload_json"], "continuation project")
                if not _uses_reading(payload):
                    raise InsightConflict("该工程已绑定正式分析，不能用阅读笔记覆盖")
                previous = payload["reading"]
                old_end = previous["sections"][-1]["endPage"]
                cutoff = payload["sourcePage"]
                # A full reread of a shortened book supersedes its old range. A prefix never does.
                if through < old_end and through < len(originals):
                    if through != cutoff or not _reading_matches(previous, originals):
                        raise InsightConflict("本次范围会丢失后段笔记，请先核对完整原稿和承接位置")
                    tail = [s for s in previous["sections"] if s["endPage"] > through]
                    reading = {**previous, "sections": sections + tail}
                if previous != reading:
                    if cutoff == old_end or cutoff > through:
                        cutoff = through
                    if not any(s["endPage"] == cutoff for s in sections):
                        raise InsightConflict(f"请在第 {cutoff} 页结束一段笔记，保留已选的承接位置")
                    payload.update(reading=reading, sourcePage=cutoff)
                    connection.execute(update(continuation_projects).where(continuation_projects.c.id == project_id).values(
                        payload_json=_json(payload), revision=project["revision"] + 1, updated_at=now,
                    ))
            if characters:
                self._add_source_characters(connection, project_id, characters)
            result = self._project_dto(connection, self._require_project(connection, project_id))
            _record_idempotency(
                connection, scope=scope, key=idempotency_key, request_hash=request_hash, response=result,
                http_status=200, resource_type="continuation_project", resource_id=project_id, now=now,
            )
            return result

    def sync_latest(
        self,
        *,
        idempotency_key: str,
        book_id: str,
        expected_project_id: str | None = None,
        base_revision: int | None = None,
    ) -> dict[str, Any]:
        now = utcnow()
        with immediate_transaction(self.engine) as connection:
            scope = f"POST:syncContinuationAnalysis:{book_id}"
            request_hash, replay = _idempotency_replay(
                connection,
                scope=scope,
                key=idempotency_key,
                payload={"projectId": expected_project_id, "baseRevision": base_revision} if expected_project_id else {},
                now=now,
            )
            if replay is not None:
                return replay
            project = self._source_target(connection, book_id, expected_project_id, base_revision)
            payload = _required_mapping_json(project["payload_json"], "continuation project") if project else {}
            through = payload["sourcePage"] if _uses_reading(payload) else None
            snapshot, timeline = self._sync_source(connection, book_id, through)
            if snapshot is None or timeline is None:
                raise InsightConflict("当前正式分析或时间线不完整或已过期，请先在漫画分析中核对，原工程已保留")
            run_id = snapshot.source_run_id
            source = {"analysisInputs": _snapshot_inputs(snapshot), "analysisInputFingerprint": snapshot.fingerprint}
            if project is None:
                project_id = self._create_project(connection, book_id, source, now, run_id=run_id)
            else:
                project_id = str(project["id"])
                if project["source_run_id"] != run_id or _project_source(payload) != source:
                    # An explicit sync switches the source. Keep the previous reading with this project.
                    payload.update(source)
                    connection.execute(update(continuation_projects).where(continuation_projects.c.id == project_id).values(
                        source_run_id=run_id, payload_json=_json(payload),
                        revision=int(project["revision"]) + 1, updated_at=now,
                    ))
            profiles = connection.execute(select(timeline_characters.c.name, timeline_characters.c.payload_json).where(
                timeline_characters.c.timeline_version_id == timeline["id"],
            ))
            self._add_source_characters(connection, project_id, {
                name: _mapping(_load(profile)) for name, profile in profiles
            })
            response = self._project_dto(connection, self._read_project(connection, project_id))
            _record_idempotency(
                connection,
                scope=scope,
                key=idempotency_key,
                request_hash=request_hash,
                response=response,
                http_status=200,
                resource_type="continuation_project",
                resource_id=project_id,
                now=now,
            )
            return response

    def update_project(
        self,
        *,
        idempotency_key: str,
        project_id: str,
        base_revision: int,
        config: Mapping[str, Any],
        script_alternatives: object = None,
        series_notes: str | None = None,
    ) -> dict[str, Any]:
        base_revision = _positive_integer(base_revision, "baseRevision")
        normalized = _validated_project_config(config)
        edits = {}
        if script_alternatives is not None:
            edits["scriptAlternatives"] = _validated_script_alternatives(script_alternatives)
        if series_notes is not None:
            edits["seriesNotes"] = series_notes
        now = utcnow()
        with immediate_transaction(self.engine) as connection:
            scope = f"PATCH:updateContinuationProject:{project_id}"
            request_hash, replay = _idempotency_replay(
                connection,
                scope=scope,
                key=idempotency_key,
                payload={"baseRevision": base_revision, "config": normalized, **edits},
                now=now,
            )
            if replay is not None:
                return replay
            current = self._require_project(connection, project_id)
            try:
                current_payload = _required_mapping_json(
                    current["payload_json"],
                    "continuation project",
                )
                normalized.update(_project_source(current_payload))
            except (json.JSONDecodeError, TypeError, ValueError) as exc:
                raise InsightConflict(
                    "continuation project schema is invalid; clear the project"
                ) from exc
            if _uses_reading(current_payload):
                sections = current_payload["reading"]["sections"]
                cutoff = normalized.setdefault("sourcePage", sections[-1]["endPage"])
                if not any(s["endPage"] == cutoff for s in sections):
                    raise ValueError("承接位置应为阅读笔记的段末；如需从其他页承接，请先按该页拆分笔记")
            # Keep editorial notes out of source material, scripts and generation prompts.
            for field in ("typesettingChapterId", "previousEpisode", "reading", "scriptAlternatives", "seriesNotes"):
                if field in current_payload:
                    normalized[field] = current_payload[field]
            normalized.update(edits)
            changed = connection.execute(
                update(continuation_projects)
                .where(
                    continuation_projects.c.id == project_id,
                    continuation_projects.c.revision == base_revision,
                )
                .values(
                    payload_json=_json(normalized),
                    revision=base_revision + 1,
                    updated_at=now,
                )
            )
            if changed.rowcount != 1:
                raise InsightConflict("续写设置已在其他窗口更新，请保留本地修改后重新打开")
            connection.execute(
                delete(continuation_pages).where(
                    continuation_pages.c.project_id == project_id,
                    continuation_pages.c.ordinal > normalized["pageCount"],
                )
            )
            row = connection.execute(
                select(continuation_projects).where(
                    continuation_projects.c.id == project_id
                )
            ).mappings().one()
            response = self._project_dto(connection, row)
            _record_idempotency(
                connection,
                scope=scope,
                key=idempotency_key,
                request_hash=request_hash,
                response=response,
                http_status=200,
                resource_type="continuation_project",
                resource_id=project_id,
                now=now,
            )
            return response

    def set_project_references(
        self,
        *,
        idempotency_key: str,
        project_id: str,
        base_revision: int,
        asset_ids: Sequence[str],
        scene_refs: object = None,
    ) -> dict[str, Any]:
        base_revision = _positive_integer(base_revision, "baseRevision")
        normalized = list(asset_ids)
        if any(not isinstance(value, str) or not value for value in normalized):
            raise ValueError("reference assetIds must be non-empty strings")
        if len(set(normalized)) != len(normalized):
            raise ValueError("reference assetIds must be unique")
        if scene_refs is not None:
            scene_refs = scene_references(scene_refs)
        now = utcnow()
        with immediate_transaction(self.engine) as connection:
            scope = f"PUT:setContinuationReferences:{project_id}"
            request_hash, replay = _idempotency_replay(
                connection,
                scope=scope,
                key=idempotency_key,
                payload={
                    "baseRevision": base_revision,
                    "assetIds": normalized,
                    **({"sceneReferences": scene_refs} if scene_refs is not None else {}),
                },
                now=now,
            )
            if replay is not None:
                return replay
            self._require_project(connection, project_id)
            if scene_refs is None:
                _, scene_refs = _project_reference_catalog(connection, project_id)
            by_asset: dict[str, list[dict[str, str]]] = {}
            for reference in scene_refs:
                by_asset.setdefault(reference["assetId"], []).append(reference)
            all_ids = list(dict.fromkeys([*normalized, *by_asset]))
            if all_ids:
                asset_rows = {
                    str(row["id"]): str(row["mime_type"])
                    for row in connection.execute(
                        select(assets.c.id, assets.c.mime_type).where(
                            assets.c.id.in_(all_ids),
                            assets.c.owner_user_id == effective_owner_id(),
                        )
                    ).mappings()
                }
                if set(asset_rows) != set(all_ids):
                    raise InsightNotFound("reference asset not found")
                if any(
                    not mime_type.startswith("image/")
                    for mime_type in asset_rows.values()
                ):
                    raise ValueError("continuation references must be images")
            changed = connection.execute(
                update(continuation_projects)
                .where(
                    continuation_projects.c.id == project_id,
                    continuation_projects.c.revision == base_revision,
                )
                .values(
                    revision=base_revision + 1,
                    updated_at=now,
                )
            )
            if changed.rowcount != 1:
                raise InsightConflict(
                    "续写参考已在其他窗口更新，请保留本地修改后重新打开"
                )
            connection.execute(
                delete(continuation_project_reference_assets).where(
                    continuation_project_reference_assets.c.project_id
                    == project_id
                )
            )
            if all_ids:
                connection.execute(
                    insert(continuation_project_reference_assets),
                    [
                        {
                            "project_id": project_id,
                            "ordinal": ordinal,
                            "asset_id": asset_id,
                            "is_style": asset_id in normalized,
                            "scene_references_json": _json(by_asset[asset_id]) if asset_id in by_asset else None,
                        }
                        for ordinal, asset_id in enumerate(
                            all_ids,
                            start=1,
                        )
                    ],
                )
            row = connection.execute(
                select(continuation_projects).where(
                    continuation_projects.c.id == project_id
                )
            ).mappings().one()
            response = self._project_dto(connection, row)
            _record_idempotency(
                connection,
                scope=scope,
                key=idempotency_key,
                request_hash=request_hash,
                response=response,
                http_status=200,
                resource_type="continuation_project",
                resource_id=project_id,
                now=now,
            )
            return response

    def update_script(
        self,
        *,
        idempotency_key: str,
        project_id: str,
        base_revision: int,
        content: str,
    ) -> dict[str, Any]:
        if (
            isinstance(base_revision, bool)
            or not isinstance(base_revision, int)
            or base_revision < 0
        ):
            raise ValueError("baseRevision must be a non-negative integer")
        if not isinstance(content, str) or not content.strip():
            raise ValueError("continuation script content is required")
        now = utcnow()
        with immediate_transaction(self.engine) as connection:
            scope = f"PATCH:updateContinuationScript:{project_id}"
            request_hash, replay = _idempotency_replay(
                connection,
                scope=scope,
                key=idempotency_key,
                payload={
                    "baseRevision": base_revision,
                    "content": content,
                },
                now=now,
            )
            if replay is not None:
                return replay
            self._require_project(connection, project_id)
            row = connection.execute(
                select(continuation_scripts).where(
                    continuation_scripts.c.project_id == project_id
                )
            ).mappings().one_or_none()
            if row is None:
                if base_revision != 0:
                    raise InsightConflict("continuation script does not exist")
                script_id = str(uuid.uuid4())
                revision = 1
                connection.execute(
                    insert(continuation_scripts).values(
                        id=script_id,
                        project_id=project_id,
                        revision=revision,
                        content=content,
                        created_at=now,
                        updated_at=now,
                    )
                )
            else:
                if int(row["revision"]) != base_revision:
                    raise InsightConflict(
                        "脚本已在其他窗口更新，请复制未保存的内容后重新打开"
                    )
                script_id = str(row["id"])
                revision = base_revision + 1
                connection.execute(
                    update(continuation_scripts)
                    .where(
                        continuation_scripts.c.id == script_id,
                        continuation_scripts.c.revision == base_revision,
                    )
                    .values(
                        content=content,
                        revision=revision,
                        updated_at=now,
                    )
                )
            connection.execute(
                update(continuation_pages)
                .where(continuation_pages.c.project_id == project_id)
                .values(
                    payload_json=func.json_set(
                        continuation_pages.c.payload_json,
                        "$.staleReason",
                        "script_changed",
                    ),
                    revision=continuation_pages.c.revision + 1,
                )
            )
            response = {
                "scriptId": script_id,
                "projectId": project_id,
                "revision": revision,
                "content": content,
            }
            _record_idempotency(
                connection,
                scope=scope,
                key=idempotency_key,
                request_hash=request_hash,
                response=response,
                http_status=200,
                resource_type="continuation_script",
                resource_id=script_id,
                now=now,
            )
            return response

    def create_storyboards(
        self, *, project_id: str, base_revision: int, script_revision: int,
        pages: list[dict[str, Any]], idempotency_key: str,
    ) -> dict[str, Any]:
        """Insert authored pages without queuing a model or replacing existing work."""
        if not isinstance(pages, list) or not all(isinstance(page, dict) for page in pages):
            raise ValueError("pages must be a list of storyboards")
        ordinals = _selected_ordinals([page.get("ordinal") for page in pages])
        now = utcnow()
        with immediate_transaction(self.engine) as connection:
            scope = f"POST:createContinuationStoryboards:{project_id}"
            request_hash, replay = _idempotency_replay(
                connection, scope=scope, key=idempotency_key, now=now,
                payload={"baseRevision": base_revision, "scriptRevision": script_revision, "pages": pages},
            )
            if replay is not None:
                return replay
            project = self._require_project(connection, project_id)
            script = connection.scalar(select(continuation_scripts.c.revision).where(
                continuation_scripts.c.project_id == project_id,
            ))
            if project["revision"] != base_revision or script != script_revision:
                raise InsightConflict("续写设置或剧本已更新，请核对后再保存分镜")
            if ordinals[-1] > _load(project["payload_json"])["pageCount"]:
                raise ValueError("分镜页码超出本话篇幅")
            if connection.scalar(select(continuation_pages.c.id).where(
                continuation_pages.c.project_id == project_id, continuation_pages.c.ordinal.in_(ordinals),
            ).limit(1)):
                raise InsightConflict("已有同页分镜，请取最新校样后按页修改")
            connection.execute(insert(continuation_pages), [
                {"id": str(uuid.uuid4()), "project_id": project_id, "ordinal": page["ordinal"],
                 "revision": 1, "payload_json": _json(_storyboard_payload(page, generated=False))}
                for page in pages
            ])
            response = {"ordinals": ordinals}
            _record_idempotency(
                connection, scope=scope, key=idempotency_key, request_hash=request_hash, response=response,
                http_status=201, resource_type="continuation_project", resource_id=project_id, now=now,
            )
            return response

    def update_page(
        self,
        *,
        idempotency_key: str,
        page_id: str,
        base_revision: int,
        payload: Mapping[str, Any],
    ) -> dict[str, Any]:
        base_revision = _positive_integer(base_revision, "baseRevision")
        normalized = _validated_page_payload(payload)
        now = utcnow()
        with immediate_transaction(self.engine) as connection:
            scope = f"PATCH:updateContinuationPage:{page_id}"
            request_hash, replay = _idempotency_replay(
                connection,
                scope=scope,
                key=idempotency_key,
                payload={
                    "baseRevision": base_revision,
                    "payload": normalized,
                },
                now=now,
            )
            if replay is not None:
                return replay
            if "readingOrder" in normalized:
                previous_order = connection.scalar(select(
                    func.json_extract(continuation_pages.c.payload_json, "$.readingOrder"),
                ).where(continuation_pages.c.id == page_id, continuation_pages.c.revision == base_revision))
                if previous_order and previous_order != normalized["readingOrder"]:
                    normalized = _validated_page_payload(normalized, arrange_dialogue=True)
            changed = connection.execute(
                update(continuation_pages)
                .where(
                    continuation_pages.c.id == page_id,
                    continuation_pages.c.revision == base_revision,
                )
                .values(
                    payload_json=_json(normalized),
                    revision=base_revision + 1,
                )
            )
            if changed.rowcount != 1:
                self._raise_page_cas(connection, page_id)
            project_id, chapter_id = connection.execute(select(
                continuation_pages.c.project_id,
                func.json_extract(continuation_projects.c.payload_json, "$.typesettingChapterId"),
            ).join(continuation_projects, continuation_projects.c.id == continuation_pages.c.project_id)
              .where(continuation_pages.c.id == page_id)).one()
            self._require_project(connection, project_id)
            characters, forms = _character_reference_catalog(connection, project_id)
            row, page_payload, scene_start, names = next(
                entry for entry in _scene_pages(_continuation_page_rows(connection, project_id), characters, forms)
                if entry[0]["id"] == page_id
            )
            versions = connection.execute(select(continuation_image_versions).where(
                continuation_image_versions.c.continuation_page_id == page_id,
            ).order_by(continuation_image_versions.c.version.desc())).mappings().all()
            unplaced = unplaced_dialogue_paths(connection, chapter_id)
            response = _page_dto(
                row, page_payload, image_versions=versions,
                cast=_page_cast(page_payload, characters, forms, names, scene_start),
                lettering_pending=typesetting_page_path(row["ordinal"]) in unplaced,
            )
            _record_idempotency(
                connection,
                scope=scope,
                key=idempotency_key,
                request_hash=request_hash,
                response=response,
                http_status=200,
                resource_type="continuation_page",
                resource_id=page_id,
                now=now,
            )
            return response

    def import_page_image(
        self, *, page_id: str, base_revision: int, upload: BinaryIO, importer: ImageImportService,
        content_checksum: str, idempotency_key: str, box: list[int] | None, version: int | None,
    ) -> dict[str, Any]:
        if (box is None) != (version is None):
            raise ValueError("局部导入需要同时提供 box 和采用稿 version")
        command = dict(scope=f"POST:importContinuationPageImage:{page_id}", key=idempotency_key)
        payload = {"baseRevision": base_revision, "contentChecksum": content_checksum, "box": box, "version": version}

        def current(connection):
            page = _page_with_artwork(connection, page_id)
            if page is None or page["revision"] != base_revision:
                self._raise_page_cas(connection, page_id)
            return page, self._require_project(connection, page["project_id"])

        # Decode and publish outside the write transaction. Recheck the drawing before attaching it.
        with self.engine.connect() as connection:
            _, replay = _idempotency_replay(connection, **command, payload=payload, now=utcnow())
            if replay is not None:
                return replay
            page, project = current(connection)
            board = _validated_page_payload(_mapping(_load(page["payload_json"])))
            if board.get("staleReason") or board["status"] != "ready":
                raise InsightConflict("请先确认本页分镜再导入画稿")
            if version is not None and page["version"] != version:
                raise InsightConflict("当前采用的画面已更新，请重新框选")
            if box is not None:
                layout = page["dialogue_layout_json"]
                generation = _redraw_generation(_generation(page))
            else:
                editable = _mapping(_load(project["payload_json"])).get("editableDialogue", False)
                layout = _json(board["lettering"]) if editable and "lettering" in board else None
                generation = {"readingOrder": board.get("readingOrder", "rtl"), "dialogueText": board["dialogueText"]}
        path = page["relative_path"]
        previous = importer.storage.resolve_relative_path(path) if path else None
        fitted = fit_page_image(upload, previous, box)
        if fitted is None:
            raise ValueError("请提供与采用稿同宽高比的完整页面")
        asset, thumbnail = importer.publish_standalone_image(fitted)
        with immediate_transaction(self.engine) as connection:
            now = utcnow()
            request_hash, replay = _idempotency_replay(connection, **command, payload=payload, now=now)
            if replay is not None:
                return replay
            saved, latest = current(connection)
            if saved["version"] != page["version"] or latest["revision"] != project["revision"]:
                raise InsightConflict("续写工程已更新，请核对后再导入")
            result = _insert_image_version(connection, page_id, asset.id, thumbnail.id, layout, generation)
            _record_idempotency(connection, **command, request_hash=request_hash, response=result, http_status=200,
                                resource_type="continuation_page", resource_id=page_id, now=now)
            return result

    def switch_image_version(
        self,
        *,
        idempotency_key: str,
        continuation_page_id: str,
        version: int,
        base_revision: int | None = None,
    ) -> dict[str, Any]:
        version = _positive_integer(version, "version")
        now = utcnow()
        with immediate_transaction(self.engine) as connection:
            scope = (
                "POST:activateContinuationImage:"
                f"{continuation_page_id}:{version}"
            )
            request_hash, replay = _idempotency_replay(
                connection,
                scope=scope,
                key=idempotency_key,
                payload={"baseRevision": base_revision} if base_revision is not None else {},
                now=now,
            )
            if replay is not None:
                return replay
            target = connection.execute(
                select(continuation_image_versions, continuation_pages.c.project_id, continuation_pages.c.revision)
                .join(continuation_pages, continuation_pages.c.id == continuation_image_versions.c.continuation_page_id)
                .where(
                    continuation_image_versions.c.continuation_page_id
                    == continuation_page_id,
                    continuation_image_versions.c.version == version,
                )
            ).mappings().one_or_none()
            if target is None:
                raise InsightNotFound("continuation image version not found")
            self._require_project(connection, target["project_id"])
            if base_revision is not None and target["revision"] != base_revision:
                raise InsightConflict("续写页面已更新，请重新核对画面后再采用")
            if not target["is_active"]:
                _activate_image_version(connection, continuation_page_id, target["id"], now)
            response = {
                "continuationPageId": continuation_page_id,
                "version": version,
                "assetId": str(target["asset_id"]),
            }
            _record_idempotency(
                connection,
                scope=scope,
                key=idempotency_key,
                request_hash=request_hash,
                response=response,
                http_status=200,
                resource_type="continuation_page",
                resource_id=continuation_page_id,
                now=now,
            )
            return response

    def create_character(
        self,
        *,
        idempotency_key: str,
        project_id: str,
        name: str,
        aliases: Sequence[str],
        enabled: bool,
        payload: Mapping[str, Any],
    ) -> dict[str, Any]:
        name, aliases = _normalize_character_identity(name, aliases)
        if not isinstance(enabled, bool):
            raise ValueError("enabled must be a boolean")
        if not isinstance(payload, Mapping):
            raise ValueError("character payload must be an object")
        normalized_payload = dict(payload)
        now = utcnow()
        with immediate_transaction(self.engine) as connection:
            scope = f"POST:createContinuationCharacter:{project_id}"
            request_hash, replay = _idempotency_replay(
                connection,
                scope=scope,
                key=idempotency_key,
                payload={
                    "name": name,
                    "aliases": aliases,
                    "enabled": enabled,
                    "payload": normalized_payload,
                },
                now=now,
            )
            if replay is not None:
                return replay
            self._require_project(connection, project_id)
            character_id = str(uuid.uuid4())
            connection.execute(
                insert(continuation_characters).values(
                    id=character_id,
                    project_id=project_id,
                    name=name,
                    aliases_json=_json(aliases),
                    enabled=enabled,
                    payload_json=_json(normalized_payload),
                    revision=1,
                    created_at=now,
                    updated_at=now,
                )
            )
            row = connection.execute(
                select(continuation_characters).where(
                    continuation_characters.c.id == character_id
                )
            ).mappings().one()
            response = _character_dto(row)
            _record_idempotency(
                connection,
                scope=scope,
                key=idempotency_key,
                request_hash=request_hash,
                response=response,
                http_status=201,
                resource_type="continuation_character",
                resource_id=character_id,
                now=now,
            )
            return response

    def update_character(
        self,
        *,
        idempotency_key: str,
        character_id: str,
        base_revision: int,
        name: str,
        aliases: Sequence[str],
        enabled: bool,
        payload: Mapping[str, Any],
    ) -> dict[str, Any]:
        base_revision = _positive_integer(base_revision, "baseRevision")
        name, aliases = _normalize_character_identity(name, aliases)
        if not isinstance(enabled, bool):
            raise ValueError("enabled must be a boolean")
        if not isinstance(payload, Mapping):
            raise ValueError("character payload must be an object")
        normalized_payload = dict(payload)
        now = utcnow()
        with immediate_transaction(self.engine) as connection:
            scope = f"PATCH:updateContinuationCharacter:{character_id}"
            request_hash, replay = _idempotency_replay(
                connection,
                scope=scope,
                key=idempotency_key,
                payload={
                    "baseRevision": base_revision,
                    "name": name,
                    "aliases": aliases,
                    "enabled": enabled,
                    "payload": normalized_payload,
                },
                now=now,
            )
            if replay is not None:
                return replay
            self._require_character_project(connection, character_id=character_id)
            changed = connection.execute(
                update(continuation_characters)
                .where(
                    continuation_characters.c.id == character_id,
                    continuation_characters.c.revision == base_revision,
                )
                .values(
                    name=name,
                    aliases_json=_json(aliases),
                    enabled=enabled,
                    payload_json=_json(normalized_payload),
                    revision=base_revision + 1,
                    updated_at=now,
                )
            )
            if changed.rowcount != 1:
                raise InsightConflict("角色已更新，请重新打开角色档案")
            row = connection.execute(
                select(continuation_characters).where(
                    continuation_characters.c.id == character_id
                )
            ).mappings().one()
            response = _character_dto(row)
            _record_idempotency(
                connection,
                scope=scope,
                key=idempotency_key,
                request_hash=request_hash,
                response=response,
                http_status=200,
                resource_type="continuation_character",
                resource_id=character_id,
                now=now,
            )
            return response

    def delete_character(
        self,
        *,
        idempotency_key: str,
        character_id: str,
        base_revision: int,
    ) -> None:
        base_revision = _positive_integer(base_revision, "baseRevision")
        now = utcnow()
        with immediate_transaction(self.engine) as connection:
            scope = f"DELETE:deleteContinuationCharacter:{character_id}"
            request_hash, replay = _idempotency_replay(
                connection,
                scope=scope,
                key=idempotency_key,
                payload={"baseRevision": base_revision},
                now=now,
            )
            if replay is not None:
                return
            self._require_character_project(connection, character_id=character_id)
            changed = connection.execute(
                delete(continuation_characters).where(
                    continuation_characters.c.id == character_id,
                    continuation_characters.c.revision == base_revision,
                )
            )
            if changed.rowcount != 1:
                raise InsightConflict("角色已更新，请重新打开角色档案")
            _record_idempotency(
                connection,
                scope=scope,
                key=idempotency_key,
                request_hash=request_hash,
                response={"deleted": True},
                http_status=200,
                resource_type="continuation_character",
                resource_id=character_id,
                now=now,
            )

    def create_form(
        self,
        *,
        idempotency_key: str,
        character_id: str,
        name: str,
        payload: Mapping[str, Any],
    ) -> dict[str, Any]:
        name = _form_name(name)
        if not isinstance(payload, Mapping):
            raise ValueError("form payload must be an object")
        normalized_payload = dict(payload)
        now = utcnow()
        with immediate_transaction(self.engine) as connection:
            scope = f"POST:createContinuationForm:{character_id}"
            request_hash, replay = _idempotency_replay(
                connection,
                scope=scope,
                key=idempotency_key,
                payload={"name": name, "payload": normalized_payload},
                now=now,
            )
            if replay is not None:
                return replay
            self._require_character_project(connection, character_id=character_id)
            form_id = str(uuid.uuid4())
            connection.execute(
                insert(continuation_character_forms).values(
                    id=form_id,
                    character_id=character_id,
                    name=name,
                    payload_json=_json(normalized_payload),
                    revision=1,
                    created_at=now,
                    updated_at=now,
                )
            )
            row = connection.execute(
                select(continuation_character_forms).where(
                    continuation_character_forms.c.id == form_id
                )
            ).mappings().one()
            response = self._form_dto(row, image_versions=[])
            _record_idempotency(
                connection,
                scope=scope,
                key=idempotency_key,
                request_hash=request_hash,
                response=response,
                http_status=201,
                resource_type="continuation_form",
                resource_id=form_id,
                now=now,
            )
            return response

    def update_form(
        self,
        *,
        idempotency_key: str,
        form_id: str,
        base_revision: int,
        name: str,
        payload: Mapping[str, Any],
    ) -> dict[str, Any]:
        base_revision = _positive_integer(base_revision, "baseRevision")
        name = _form_name(name)
        if not isinstance(payload, Mapping):
            raise ValueError("form payload must be an object")
        normalized_payload = dict(payload)
        now = utcnow()
        with immediate_transaction(self.engine) as connection:
            scope = f"PATCH:updateContinuationForm:{form_id}"
            request_hash, replay = _idempotency_replay(
                connection,
                scope=scope,
                key=idempotency_key,
                payload={
                    "baseRevision": base_revision,
                    "name": name,
                    "payload": normalized_payload,
                },
                now=now,
            )
            if replay is not None:
                return replay
            self._require_character_project(connection, form_id=form_id)
            changed = connection.execute(
                update(continuation_character_forms)
                .where(
                    continuation_character_forms.c.id == form_id,
                    continuation_character_forms.c.revision
                    == base_revision,
                )
                .values(
                    name=name,
                    payload_json=_json(normalized_payload),
                    revision=base_revision + 1,
                    updated_at=now,
                )
            )
            if changed.rowcount != 1:
                raise InsightConflict("角色造型已更新，请重新打开角色档案")
            row = connection.execute(
                select(continuation_character_forms).where(
                    continuation_character_forms.c.id == form_id
                )
            ).mappings().one()
            versions = self._form_versions(connection, form_id)
            response = self._form_dto(row, image_versions=versions)
            _record_idempotency(
                connection,
                scope=scope,
                key=idempotency_key,
                request_hash=request_hash,
                response=response,
                http_status=200,
                resource_type="continuation_form",
                resource_id=form_id,
                now=now,
            )
            return response

    def delete_form(
        self,
        *,
        idempotency_key: str,
        form_id: str,
        base_revision: int,
    ) -> None:
        base_revision = _positive_integer(base_revision, "baseRevision")
        now = utcnow()
        with immediate_transaction(self.engine) as connection:
            scope = f"DELETE:deleteContinuationForm:{form_id}"
            request_hash, replay = _idempotency_replay(
                connection,
                scope=scope,
                key=idempotency_key,
                payload={"baseRevision": base_revision},
                now=now,
            )
            if replay is not None:
                return
            self._require_character_project(connection, form_id=form_id)
            changed = connection.execute(
                delete(continuation_character_forms).where(
                    continuation_character_forms.c.id == form_id,
                    continuation_character_forms.c.revision
                    == base_revision,
                )
            )
            if changed.rowcount != 1:
                raise InsightConflict("角色造型已更新，请重新打开角色档案")
            _record_idempotency(
                connection,
                scope=scope,
                key=idempotency_key,
                request_hash=request_hash,
                response={"deleted": True},
                http_status=200,
                resource_type="continuation_form",
                resource_id=form_id,
                now=now,
            )

    def bind_form_reference(
        self,
        *,
        idempotency_key: str,
        form_id: str,
        base_revision: int,
        asset_id: str | None,
        thumbnail_asset_id: str | None,
        content_checksum: str | None = None,
        as_version: bool = False,
    ) -> dict[str, Any]:
        base_revision = _positive_integer(base_revision, "baseRevision")
        if (asset_id is None) != (thumbnail_asset_id is None):
            raise ValueError(
                "reference asset and thumbnail must be set together"
            )
        uploading = asset_id is not None
        if as_version and not uploading:
            raise ValueError("a character sheet requires an image")
        if uploading:
            if (
                not isinstance(content_checksum, str)
                or len(content_checksum) != 64
                or any(
                    character not in "0123456789abcdef"
                    for character in content_checksum
                )
            ):
                raise ValueError("reference content checksum must be SHA-256")
        elif content_checksum is not None:
            raise ValueError("deleted reference cannot include a checksum")
        now = utcnow()
        with immediate_transaction(self.engine) as connection:
            scope = (
                _form_upload_scope(form_id, as_version)
                if uploading
                else f"DELETE:deleteContinuationReference:{form_id}"
            )
            request_hash, replay = _idempotency_replay(
                connection,
                scope=scope,
                key=idempotency_key,
                payload={
                    "baseRevision": base_revision,
                    **(
                        {"contentChecksum": content_checksum}
                        if uploading
                        else {}
                    ),
                },
                now=now,
            )
            if replay is not None:
                return replay
            if uploading:
                if (
                    not isinstance(asset_id, str)
                    or not asset_id
                    or not isinstance(thumbnail_asset_id, str)
                    or not thumbnail_asset_id
                ):
                    raise ValueError(
                        "reference asset and thumbnail IDs are required"
                    )
                existing_assets = set(
                    connection.execute(
                        select(assets.c.id).where(
                            assets.c.id.in_((asset_id, thumbnail_asset_id)),
                            assets.c.owner_user_id == effective_owner_id(),
                        )
                    ).scalars()
                )
                if existing_assets != {asset_id, thumbnail_asset_id}:
                    raise InsightNotFound("reference asset not found")
            self._require_character_project(connection, form_id=form_id)
            fields = {} if as_version else {
                "reference_asset_id": asset_id, "reference_thumbnail_asset_id": thumbnail_asset_id,
            }
            changed = connection.execute(
                update(continuation_character_forms)
                .where(
                    continuation_character_forms.c.id == form_id,
                    continuation_character_forms.c.revision == base_revision,
                )
                .values(**fields, revision=base_revision + 1, updated_at=now)
            )
            if changed.rowcount != 1:
                raise InsightConflict("角色造型已更新，请重新打开角色档案")
            if as_version:
                _insert_form_image_version(connection, form_id, asset_id, thumbnail_asset_id)
            row = connection.execute(
                select(continuation_character_forms).where(
                    continuation_character_forms.c.id == form_id
                )
            ).mappings().one()
            versions = self._form_versions(connection, form_id)
            response = self._form_dto(row, image_versions=versions)
            _record_idempotency(
                connection,
                scope=scope,
                key=idempotency_key,
                request_hash=request_hash,
                response=response,
                http_status=200,
                resource_type="continuation_form",
                resource_id=form_id,
                now=now,
            )
            return response

    def replay_form_reference_upload(
        self,
        *,
        idempotency_key: str,
        form_id: str,
        base_revision: int,
        content_checksum: str,
        as_version: bool = False,
    ) -> dict[str, Any] | None:
        base_revision = _positive_integer(base_revision, "baseRevision")
        if (
            not isinstance(content_checksum, str)
            or len(content_checksum) != 64
            or any(
                character not in "0123456789abcdef"
                for character in content_checksum
            )
        ):
            raise ValueError("reference content checksum must be SHA-256")
        with read_transaction(self.engine) as connection:
            _, replay = _idempotency_replay(
                connection,
                scope=_form_upload_scope(form_id, as_version),
                key=idempotency_key,
                payload={
                    "baseRevision": base_revision,
                    "contentChecksum": content_checksum,
                },
                now=utcnow(),
            )
            if replay is None:
                self._require_character_project(connection, form_id=form_id)
                revision = connection.scalar(select(continuation_character_forms.c.revision).where(
                    continuation_character_forms.c.id == form_id,
                ))
                if revision != base_revision:
                    raise InsightConflict("角色造型已更新，请重新打开角色档案")
            return replay

    def list_forms(
        self,
        *,
        project_id: str,
        cursor: int = 0,
        limit: int = 50,
    ) -> dict[str, Any]:
        if (
            isinstance(cursor, bool)
            or not isinstance(cursor, int)
            or cursor < 0
            or isinstance(limit, bool)
            or not isinstance(limit, int)
            or not 1 <= limit <= 200
        ):
            raise ValueError("invalid continuation form pagination")
        with read_transaction(self.engine) as connection:
            rows = list(
                connection.execute(
                    select(continuation_character_forms)
                    .join(
                        continuation_characters,
                        continuation_characters.c.id
                        == continuation_character_forms.c.character_id,
                    )
                    .where(
                        continuation_characters.c.project_id == project_id
                    )
                    .order_by(
                        continuation_characters.c.name,
                        continuation_character_forms.c.name,
                    )
                    .offset(cursor)
                    .limit(limit + 1)
                ).mappings()
            )
            has_more = len(rows) > limit
            selected_rows = rows[:limit]
            versions_by_form: dict[str, list[Mapping[str, Any]]] = {}
            if selected_rows:
                for version in connection.execute(
                    select(continuation_form_image_versions)
                    .where(
                        continuation_form_image_versions.c.form_id.in_(
                            [str(row["id"]) for row in selected_rows]
                        )
                    )
                    .order_by(
                        continuation_form_image_versions.c.form_id,
                        continuation_form_image_versions.c.version.desc(),
                    )
                ).mappings():
                    versions_by_form.setdefault(
                        str(version["form_id"]),
                        [],
                    ).append(version)
            try:
                items = [
                    self._form_dto(
                        row,
                        image_versions=versions_by_form.get(
                            str(row["id"]),
                            (),
                        ),
                    )
                    for row in selected_rows
                ]
            except (
                json.JSONDecodeError,
                KeyError,
                TypeError,
                ValueError,
            ) as exc:
                raise InsightConflict(
                    "continuation form data is invalid; clear the project"
                ) from exc
        return {
            "items": items,
            "nextCursor": cursor + limit if has_more else None,
        }

    def adopt_form_image(
        self,
        *,
        idempotency_key: str,
        form_id: str,
        version: int,
        base_revision: int,
    ) -> dict[str, Any]:
        version = _positive_integer(version, "version")
        base_revision = _positive_integer(base_revision, "baseRevision")
        now = utcnow()
        with immediate_transaction(self.engine) as connection:
            scope = f"POST:adoptContinuationFormImage:{form_id}:{version}"
            request_hash, replay = _idempotency_replay(
                connection,
                scope=scope,
                key=idempotency_key,
                payload={"baseRevision": base_revision},
                now=now,
            )
            if replay is not None:
                return replay
            versions = continuation_form_image_versions
            target = connection.execute(
                select(versions, continuation_character_forms.c.adopted_asset_id)
                .join(continuation_character_forms)
                .where(versions.c.form_id == form_id, versions.c.version == version)
            ).mappings().one_or_none()
            if target is None:
                raise InsightNotFound(
                    "continuation form image version not found"
                )
            self._require_character_project(connection, form_id=form_id)
            changed = connection.execute(
                update(continuation_character_forms)
                .where(
                    continuation_character_forms.c.id == form_id,
                    continuation_character_forms.c.revision
                    == base_revision,
                )
                .values(
                    adopted_asset_id=target["asset_id"],
                    revision=base_revision + 1,
                    updated_at=now,
                )
            )
            if changed.rowcount != 1:
                raise InsightConflict("角色造型已更新，请重新打开角色档案")
            previous = target["adopted_asset_id"]
            cleared = connection.execute(
                update(versions)
                .where(versions.c.form_id == form_id, versions.c.is_adopted.is_(True))
                .values(is_adopted=False, updated_at=now)
            )
            # Older episodes inherited just an asset ID. Keep it selectable after the switch.
            if previous and not cleared.rowcount and previous != target["asset_id"]:
                _insert_form_image_version(connection, form_id, previous, previous)
            connection.execute(
                update(versions).where(versions.c.id == target["id"])
                .values(is_adopted=True, updated_at=now)
            )
            response = {
                "formId": form_id,
                "version": version,
                "assetId": str(target["asset_id"]),
                "revision": base_revision + 1,
            }
            _record_idempotency(
                connection,
                scope=scope,
                key=idempotency_key,
                request_hash=request_hash,
                response=response,
                http_status=200,
                resource_type="continuation_form",
                resource_id=form_id,
                now=now,
            )
            return response

    def clear(
        self, *, idempotency_key: str, book_id: str,
        expected_project_id: str | None = None, base_revision: int | None = None,
    ) -> None:
        if (expected_project_id is None) != (base_revision is None):
            raise ValueError("projectId and baseRevision must be provided together")
        now = utcnow()
        with immediate_transaction(self.engine) as connection:
            scope = f"DELETE:clearContinuation:{book_id}"
            request_hash, replay = _idempotency_replay(
                connection,
                scope=scope,
                key=idempotency_key,
                payload={"projectId": expected_project_id, "baseRevision": base_revision} if expected_project_id else {},
                now=now,
            )
            if replay is not None:
                return
            project = connection.execute(latest_continuation(book_id)).mappings().one_or_none()
            project_id = project["id"] if project else None
            if expected_project_id is not None and (
                project_id != expected_project_id or project["revision"] != base_revision
            ):
                raise InsightConflict("续写草稿已变化，请重新打开后再清空")
            if project_id is not None:
                active_job = connection.execute(
                    select(jobs.c.id).where(
                        jobs.c.continuation_project_id == project_id,
                        jobs.c.status.in_(NONTERMINAL_JOB_STATUSES),
                    ).limit(1)
                ).scalar_one_or_none()
                if active_job is not None:
                    raise InsightConflict(
                        "continuation project is referenced by active work"
                    )
                if project["episode"] == 1:
                    connection.execute(delete(continuation_projects).where(continuation_projects.c.id == project_id))
                else:
                    for table in (continuation_pages, continuation_scripts):
                        connection.execute(delete(table).where(table.c.project_id == project_id))
                    payload = _required_mapping_json(project["payload_json"], "continuation project")
                    for key in ("scriptAlternatives", "typesettingChapterId"):
                        payload.pop(key, None)
                    # Discard the cleared episode's ending along with its pages.
                    payload["seriesNotes"] = connection.scalar(
                        select(func.json_extract(continuation_projects.c.payload_json, "$.seriesNotes")).where(
                            continuation_projects.c.book_id == book_id,
                            continuation_projects.c.episode == project["episode"] - 1,
                        )
                    ) or ""
                    connection.execute(update(continuation_projects).where(continuation_projects.c.id == project_id)
                                       .values(payload_json=_json(payload), revision=project["revision"] + 1, updated_at=now))
            _record_idempotency(
                connection,
                scope=scope,
                key=idempotency_key,
                request_hash=request_hash,
                response={"deleted": True},
                http_status=200,
                resource_type="continuation_project",
                resource_id=(str(project_id) if project_id is not None else None),
                now=now,
            )

    def project_by_book(self, book_id: str) -> Mapping[str, Any]:
        with self.engine.connect() as connection:
            row = connection.execute(latest_continuation(book_id)).mappings().one_or_none()
        if row is None:
            raise InsightNotFound("continuation project not found")
        return row

    def story_source(self, *, project_id: str) -> dict[str, Any]:
        """Read the same analysis edition, cutoff and adopted ending as the script job."""
        with self.engine.connect() as connection:
            project = self._read_project(connection, project_id)
            book_id = project["book_id"]
            originals = original_source_pages(connection, book_id)
        payload = _required_mapping_json(project["payload_json"], "continuation project")
        source_page = payload.get("sourcePage")
        if _uses_reading(payload):
            context = _reading_context(payload["reading"], source_page, originals)
        else:
            snapshot = self._project_snapshot_or_none(book_id=book_id, payload=payload)
            if snapshot is None:
                raise InsightConflict("续写工程引用的原作分析已不可用，请核对分析版本")
            context = _story_context(self.derived, snapshot, source_page, originals)
        notes = _reading_excerpt(payload)
        if notes and not _uses_reading(payload) and not _reading_matches(payload["reading"], originals):
            notes = []
        return {
            "projectId": project_id, "revision": project["revision"],
            "bookId": book_id, "content": context["content"], "tokenCount": context["tokenCount"],
            "pages": originals[:source_page or context["pageCount"]],
            **({"reading": notes} if notes else {}),
            **({"previousEpisode": payload["previousEpisode"]} if "previousEpisode" in payload else {}),
        }

    def start_next_episode(
        self, *, book_id: str, base_revision: int, idempotency_key: str, expected_project_id: str | None = None,
    ) -> dict[str, Any]:
        now = utcnow()
        with immediate_transaction(self.engine) as connection:
            scope = f"POST:nextContinuationEpisode:{book_id}"
            request_hash, replay = _idempotency_replay(
                connection, scope=scope, key=idempotency_key, now=now,
                payload={"baseRevision": base_revision, **({"projectId": expected_project_id} if expected_project_id else {})},
            )
            if replay is not None:
                return replay
            current = connection.execute(latest_continuation(book_id)).mappings().one_or_none()
            if (current is None or current["revision"] != base_revision
                    or (expected_project_id is not None and current["id"] != expected_project_id)):
                raise InsightConflict("续写草稿已更新，请刷新后再开始下一话")
            if connection.scalar(select(jobs.c.id).where(
                jobs.c.continuation_project_id == current["id"], jobs.c.status.in_(NONTERMINAL_JOB_STATUSES),
            ).limit(1)) is not None:
                raise InsightConflict("请先完成当前续写任务")
            story = self._project_dto(connection, current)
            chapter_pages = story["pages"]
            if len(chapter_pages) != story["config"]["pageCount"] or any(
                not any(version["active"] for version in page["imageVersions"]) for page in chapter_pages
            ):
                raise InsightConflict("请先为当前话的每页采用一张画面")
            ending = chapter_pages[-3:]
            project_id = str(uuid.uuid4())
            payload = _required_mapping_json(current["payload_json"], "continuation project")
            payload.pop("typesettingChapterId", None)
            payload.pop("scriptAlternatives", None)
            payload["direction"] = ""
            payload.setdefault("editableDialogue", True)
            dialogue = {page["ordinal"]: page["payload"]["dialogueText"] for page in ending}
            for artwork, document in adopted_pages(connection, current):
                if artwork.ordinal not in dialogue:
                    continue
                if artwork.dialogue is not None:
                    dialogue[artwork.ordinal] = artwork.dialogue
                if document is not None:
                    saved = typeset_dialogue(connection, document)
                    # A paint-only edit has no text layers. Only independent lettering can be cleared.
                    if saved or artwork.dialogue_layout_json is not None:
                        dialogue[artwork.ordinal] = saved
            payload["previousEpisode"] = {
                "episode": current["episode"],
                "ending": [
                    {
                        **{key: page["payload"][key] for key in ("storyText", "continuityText", "characters")},
                        "dialogueText": dialogue[page["ordinal"]],
                    }
                    for page in ending
                ],
                "script": (story["script"] or {}).get("content", ""),
                "assetId": next(version["assetId"] for version in ending[-1]["imageVersions"] if version["active"]),
            }
            connection.execute(insert(continuation_projects).values(
                id=project_id, book_id=book_id, owner_user_id=current["owner_user_id"],
                source_run_id=current["source_run_id"], episode=current["episode"] + 1,
                payload_json=_json(payload), created_at=now, updated_at=now,
            ))
            refs = continuation_project_reference_assets
            connection.execute(insert(refs).from_select(
                ("project_id", "ordinal", "asset_id", "is_style", "scene_references_json"),
                select(literal(project_id), refs.c.ordinal, refs.c.asset_id, refs.c.is_style,
                       refs.c.scene_references_json).where(refs.c.project_id == current["id"]),
            ))
            _inherit_character_forms(connection, current["id"], project_id, chapter_pages, now)
            row = connection.execute(select(continuation_projects).where(continuation_projects.c.id == project_id)).mappings().one()
            response = self._project_dto(connection, row)
            _record_idempotency(connection, scope=scope, key=idempotency_key, request_hash=request_hash,
                                response=response, http_status=201, resource_type="continuation_project",
                                resource_id=project_id, now=now)
            return response

    def _sync_source(self, connection, book_id, through=None):
        """Check the same published inputs when offering a switch and when committing it."""
        try:
            snapshot = self.derived.snapshot_in_transaction(connection, book_id=book_id)
        except (InsightConflict, InsightNotFound):
            return None, None
        timeline = self._snapshot_timeline(
            connection, book_id=book_id, fingerprint=snapshot.fingerprint, active_only=True, allow_stale=False,
        )
        if through and (len(snapshot.pages) < through or snapshot.pages[through - 1]["pageNumber"] != through
                        or snapshot.source_run_status == "completed_with_errors"):
            return snapshot, None
        return snapshot, timeline

    def _project_snapshot_or_none(
        self,
        *,
        book_id: str,
        payload: Mapping[str, Any],
    ) -> AnalysisInputSnapshot | None:
        try:
            _public_project_config(payload)
            source = _project_source(payload)
        except (json.JSONDecodeError, TypeError, ValueError) as exc:
            raise InsightConflict(
                "continuation project schema is invalid; clear the project"
            ) from exc
        try:
            snapshot = self.derived.snapshot(
                book_id=book_id,
                frozen_inputs=source["analysisInputs"],
            )
        except (
            InsightConflict,
            InsightNotFound,
            KeyError,
            TypeError,
            ValueError,
        ):
            return None
        return snapshot if snapshot.fingerprint == source["analysisInputFingerprint"] else None

    @staticmethod
    def _snapshot_timeline(
        connection: Connection,
        *,
        book_id: str,
        fingerprint: str | None,
        active_only: bool,
        allow_stale: bool,
    ) -> Mapping[str, Any] | None:
        if not fingerprint:
            return None
        statuses = ("ready", "degraded", "stale") if allow_stale else (
            "ready",
            "degraded",
        )
        timeline_conditions = [
            timeline_versions.c.book_id == book_id,
            timeline_versions.c.dependency_fingerprint == fingerprint,
            timeline_versions.c.status.in_(statuses),
        ]
        if active_only:
            timeline_conditions.append(
                timeline_versions.c.is_active.is_(True)
            )
        timeline = connection.execute(
            select(
                timeline_versions.c.id,
                timeline_versions.c.status,
                timeline_versions.c.run_id,
            )
            .where(*timeline_conditions)
            .order_by(timeline_versions.c.updated_at.desc())
            .limit(1)
        ).mappings().one_or_none()
        return timeline

    @staticmethod
    def _read_project(connection: Connection, project_id: str) -> Mapping[str, Any]:
        project = connection.execute(select(continuation_projects).where(
            continuation_projects.c.id == project_id,
        )).mappings().one_or_none()
        if project is None:
            raise InsightNotFound("continuation project not found")
        return project

    @classmethod
    def _require_project(cls, connection: Connection, project_id: str) -> Mapping[str, Any]:
        project = cls._read_project(connection, project_id)
        latest = latest_continuation(project["book_id"]).with_only_columns(continuation_projects.c.id)
        if connection.scalar(latest) != project_id:
            raise InsightConflict("本书已开启下一话，当前修改未保存，请保留修改后重新打开")
        return project

    @classmethod
    def _require_character_project(
        cls, connection: Connection, *, character_id: str | None = None, form_id: str | None = None,
    ) -> None:
        query = select(continuation_characters.c.project_id)
        if form_id is None:
            query = query.where(continuation_characters.c.id == character_id)
        else:
            query = query.join(continuation_character_forms).where(continuation_character_forms.c.id == form_id)
        project_id = connection.scalar(query)
        if project_id is None:
            raise InsightNotFound("continuation character form not found" if form_id else "continuation character not found")
        cls._require_project(connection, project_id)

    @staticmethod
    def _raise_page_cas(
        connection: Connection,
        page_id: str,
    ) -> None:
        if connection.execute(
            select(continuation_pages.c.id).where(
                continuation_pages.c.id == page_id
            )
        ).scalar_one_or_none() is None:
            raise InsightNotFound("continuation page not found")
        raise InsightConflict("本页分镜已在其他窗口更新，请保留本地修改后重新打开")

    @staticmethod
    def _form_versions(
        connection: Connection,
        form_id: str,
    ) -> list[Mapping[str, Any]]:
        return list(
            connection.execute(
                select(continuation_form_image_versions)
                .where(
                    continuation_form_image_versions.c.form_id == form_id
                )
                .order_by(
                    continuation_form_image_versions.c.version.desc()
                )
            ).mappings()
        )

    @staticmethod
    def _form_dto(
        row: Mapping[str, Any],
        *,
        image_versions: Sequence[Mapping[str, Any]],
    ) -> dict[str, Any]:
        try:
            payload = _required_mapping_json(
                row["payload_json"],
                "continuation form",
            )
        except (json.JSONDecodeError, TypeError, ValueError) as exc:
            raise InsightConflict(
                "continuation form data is invalid; clear the project"
            ) from exc
        return {
            "formId": str(row["id"]),
            "characterId": str(row["character_id"]),
            "name": str(row["name"]),
            "revision": int(row["revision"]),
            "payload": payload,
            "referenceAssetId": row["reference_asset_id"],
            "referenceAssetUrl": (
                f"/api/v2/assets/{row['reference_asset_id']}"
                if row["reference_asset_id"]
                else None
            ),
            "referenceThumbnailUrl": (
                f"/api/v2/assets/{row['reference_thumbnail_asset_id']}"
                if row["reference_thumbnail_asset_id"]
                else None
            ),
            "adoptedAssetId": row["adopted_asset_id"],
            "imageVersions": [
                {
                    "version": int(version["version"]),
                    "assetId": str(version["asset_id"]),
                    "assetUrl": (
                        f"/api/v2/assets/{version['asset_id']}"
                    ),
                    "thumbnailUrl": (
                        f"/api/v2/assets/"
                        f"{version['thumbnail_asset_id']}"
                    ),
                    "adopted": bool(version["is_adopted"]),
                }
                for version in image_versions
            ],
        }

    def _project_dto(
        self,
        connection: Connection,
        row: Mapping[str, Any],
    ) -> dict[str, Any]:
        script = connection.execute(
            select(continuation_scripts).where(
                continuation_scripts.c.project_id == row["id"]
            )
        ).mappings().one_or_none()
        pages_rows = list(
            connection.execute(
                select(continuation_pages)
                .where(continuation_pages.c.project_id == row["id"])
                .order_by(continuation_pages.c.ordinal)
            ).mappings()
        )
        characters, forms = _character_reference_catalog(connection, row["id"])
        references, fixed_references = _project_reference_catalog(connection, row["id"])
        versions_by_page: dict[str, list[Mapping[str, Any]]] = {}
        if pages_rows:
            for version in connection.execute(
                select(continuation_image_versions)
                .where(
                    continuation_image_versions.c.continuation_page_id.in_(
                        [str(page["id"]) for page in pages_rows]
                    )
                )
                .order_by(
                    continuation_image_versions.c.continuation_page_id,
                    continuation_image_versions.c.version.desc(),
                )
            ).mappings():
                versions_by_page.setdefault(
                    str(version["continuation_page_id"]),
                    [],
                ).append(version)
        thumbnail_by_reference: dict[str, str] = {}
        if references:
            for form in connection.execute(
                select(
                    continuation_character_forms.c.reference_asset_id,
                    continuation_character_forms.c.reference_thumbnail_asset_id,
                )
                .where(
                    continuation_character_forms.c.reference_asset_id.in_(
                        references
                    ),
                    continuation_character_forms.c.reference_thumbnail_asset_id.is_not(
                        None
                    ),
                )
                .order_by(continuation_character_forms.c.id)
            ).mappings():
                thumbnail_by_reference.setdefault(
                    str(form["reference_asset_id"]),
                    str(form["reference_thumbnail_asset_id"]),
                )
            for version in connection.execute(
                select(
                    continuation_image_versions.c.asset_id,
                    continuation_image_versions.c.thumbnail_asset_id,
                )
                .where(continuation_image_versions.c.asset_id.in_(references))
                .order_by(continuation_image_versions.c.id)
            ).mappings():
                thumbnail_by_reference.setdefault(
                    str(version["asset_id"]),
                    str(version["thumbnail_asset_id"]),
                )
            reference_source = page_assets.alias(
                "continuation_reference_source"
            )
            reference_thumbnail = page_assets.alias(
                "continuation_reference_thumbnail"
            )
            for pointer in connection.execute(
                select(
                    reference_source.c.asset_id.label("reference_asset_id"),
                    reference_thumbnail.c.asset_id.label("thumbnail_asset_id"),
                )
                .select_from(reference_source)
                .join(
                    reference_thumbnail,
                    (reference_thumbnail.c.page_id == reference_source.c.page_id)
                    & (reference_thumbnail.c.role == "thumbnail_source"),
                )
                .where(
                    reference_source.c.asset_id.in_(references),
                    reference_source.c.role == "source",
                )
            ).mappings():
                thumbnail_by_reference.setdefault(
                    str(pointer["reference_asset_id"]),
                    str(pointer["thumbnail_asset_id"]),
                )
        try:
            project_payload = _required_mapping_json(
                row["payload_json"],
                "continuation project",
            )
            public_config = _public_project_config(project_payload)
            style = _style_reference_ids(connection, row["id"], {
                "projectConfig": public_config, "bookId": row["book_id"], **_project_source(project_payload),
            })
            chapter = typesetting_chapter(connection, project_payload.get("typesettingChapterId"))
            unplaced = unplaced_dialogue_paths(connection, chapter["id"]) if chapter else set()
            page_items = [
                _page_dto(
                    page, payload,
                    image_versions=versions_by_page.get(str(page["id"]), ()),
                    cast=_page_cast(payload, characters, forms, names, scene_start),
                    lettering_pending=typesetting_page_path(page["ordinal"]) in unplaced,
                )
                for page, payload, scene_start, names in _scene_pages(pages_rows, characters, forms)
            ]
            character_items = [
                _character_dto(character)
                for character in characters.values()
            ]
        except (
            json.JSONDecodeError,
            KeyError,
            TypeError,
            ValueError,
        ) as exc:
            raise InsightConflict(
                "continuation project data is invalid; clear the project"
            ) from exc
        return {
            "projectId": str(row["id"]),
            "bookId": str(row["book_id"]),
            "episode": int(row["episode"]),
            "sourceRunId": row["source_run_id"],
            "sourceKind": "reading" if _uses_reading(project_payload) else "analysis",
            "revision": int(row["revision"]),
            "config": public_config,
            "imageSize": _reference_image_size(connection, style) or DEFAULT_GUIDE_SIZE,
            "styleAssetIds": style,
            **({"typesettingChapterId": chapter["id"]} if chapter else {}),
            "scriptAlternatives": project_payload.get("scriptAlternatives", []),
            "seriesNotes": project_payload.get("seriesNotes", ""),
            "script": (
                {
                    "scriptId": str(script["id"]),
                    "revision": int(script["revision"]),
                    "content": str(script["content"]),
                }
                if script
                else None
            ),
            "pages": page_items,
            "referenceAssets": [
                {
                    "assetId": str(asset_id),
                    "assetUrl": f"/api/v2/assets/{asset_id}",
                    "thumbnailUrl": (
                        f"/api/v2/assets/"
                        f"{thumbnail_by_reference.get(str(asset_id), str(asset_id))}"
                    ),
                }
                for asset_id in references
            ],
            "characters": character_items,
            **({"sceneReferences": fixed_references} if fixed_references else {}),
        }

    @staticmethod
    def insert_script_result(
        connection: Connection,
        *,
        project_id: str,
        base_revision: int,
        content: str,
    ) -> int:
        now = utcnow()
        row = connection.execute(
            select(continuation_scripts).where(
                continuation_scripts.c.project_id == project_id
            )
        ).mappings().one_or_none()
        if row is None:
            if base_revision != 0:
                raise JobConflict("frozen continuation script disappeared")
            connection.execute(
                insert(continuation_scripts).values(
                    id=str(uuid.uuid4()),
                    project_id=project_id,
                    revision=1,
                    content=content,
                    created_at=now,
                    updated_at=now,
                )
            )
            connection.execute(
                update(continuation_pages)
                .where(
                    continuation_pages.c.project_id == project_id,
                    func.json_extract(continuation_pages.c.payload_json, "$.storyText") != "",
                )
                .values(
                    payload_json=func.json_set(
                        continuation_pages.c.payload_json,
                        "$.staleReason",
                        "script_changed",
                    ),
                    revision=continuation_pages.c.revision + 1,
                )
            )
            return 1
        if int(row["revision"]) != base_revision:
            raise JobConflict(
                "continuation script was edited while generation ran"
            )
        connection.execute(
            update(continuation_scripts)
            .where(
                continuation_scripts.c.id == row["id"],
                continuation_scripts.c.revision == base_revision,
            )
            .values(
                revision=base_revision + 1,
                content=content,
                updated_at=now,
            )
        )
        connection.execute(
            update(continuation_pages)
            .where(continuation_pages.c.project_id == project_id)
            .values(
                payload_json=func.json_set(
                    continuation_pages.c.payload_json,
                    "$.staleReason",
                    "script_changed",
                ),
                revision=continuation_pages.c.revision + 1,
            )
        )
        return base_revision + 1

    @staticmethod
    def insert_page_result(
        connection: Connection,
        *,
        page_id: str,
        base_revision: int,
        payload: Mapping[str, Any],
    ) -> int:
        normalized = _validated_page_payload(payload)
        changed = connection.execute(
            update(continuation_pages)
            .where(
                continuation_pages.c.id == page_id,
                continuation_pages.c.revision == base_revision,
            )
            .values(
                revision=base_revision + 1,
                payload_json=_json(normalized),
            )
        )
        if changed.rowcount != 1:
            raise JobConflict(
                "continuation page was edited while generation ran"
            )
        return base_revision + 1


class ContinuationCommandService:
    def __init__(self, engine: Engine, *, expected_project_id: str | None = None) -> None:
        self.engine = engine
        self.expected_project_id = expected_project_id
        self.repository = ContinuationRepository(engine)
        self.jobs = JobQueueRepository(engine)
        self.settings = SettingsResolver(engine)

    def _project(self, book_id: str) -> Mapping[str, Any]:
        project = self.repository.project_by_book(book_id)
        if self.expected_project_id is not None and self.expected_project_id != project["id"]:
            raise InsightConflict("已切换续写草稿，请重新打开后再提交任务")
        return project

    @staticmethod
    def _assert_project_snapshot(
        connection: Connection,
        *,
        project_id: str,
        book_id: str,
        revision: int,
    ) -> None:
        current = connection.execute(latest_continuation(book_id).with_only_columns(
            continuation_projects.c.id, continuation_projects.c.revision,
        )).one_or_none()
        if current is None or current.id != project_id or current.revision != revision:
            raise InsightConflict(
                "continuation project changed while the job was being created"
            )

    @staticmethod
    def _assert_script_snapshot(
        connection: Connection,
        *,
        project_id: str,
        script_id: str | None,
        revision: int,
    ) -> None:
        current = connection.execute(
            select(
                continuation_scripts.c.id,
                continuation_scripts.c.revision,
            ).where(continuation_scripts.c.project_id == project_id)
        ).mappings().one_or_none()
        if script_id is None:
            unchanged = current is None and revision == 0
        else:
            unchanged = (
                current is not None
                and str(current["id"]) == script_id
                and int(current["revision"]) == revision
            )
        if not unchanged:
            raise InsightConflict(
                "continuation script changed while the job was being created"
            )

    @staticmethod
    def _assert_page_snapshots(
        connection: Connection,
        *,
        project_id: str,
        targets: Sequence[Mapping[str, Any]],
        ordinals: Sequence[int] | None,
    ) -> None:
        statement = select(
            continuation_pages.c.id,
            continuation_pages.c.ordinal,
            continuation_pages.c.revision,
        ).where(continuation_pages.c.project_id == project_id)
        if ordinals is not None:
            statement = statement.where(
                continuation_pages.c.ordinal.in_(tuple(ordinals))
            )
        current = {
            int(row["ordinal"]): (
                str(row["id"]),
                int(row["revision"]),
            )
            for row in connection.execute(statement).mappings()
        }
        expected = {
            int(target["ordinal"]): (
                str(target["pageId"]),
                int(target["baseRevision"]),
            )
            for target in targets
        }
        if current != expected:
            raise InsightConflict(
                "continuation pages changed while the job was being created"
            )

    def create_script_job(
        self,
        *,
        book_id: str,
        idempotency_key: str,
    ) -> dict[str, object]:
        idempotency_scope = f"POST:createContinuationJob:{book_id}"
        idempotency_payload = {"kind": "script"}
        replay = self.jobs.idempotency_replay(
            scope=idempotency_scope,
            key=idempotency_key,
            payload=idempotency_payload,
        )
        if replay is not None:
            return replay
        project = self._project(book_id)
        with self.engine.connect() as connection:
            script = connection.execute(
                select(continuation_scripts).where(
                    continuation_scripts.c.project_id == project["id"]
                )
            ).mappings().one_or_none()
        project_id = str(project["id"])
        project_revision = int(project["revision"])
        script_id = str(script["id"]) if script else None
        script_revision = int(script["revision"]) if script else 0
        config = self._config(book_id, project)
        config.update(
            {
                "continuationAction": "script",
                "projectId": project_id,
                "baseScriptRevision": script_revision,
            }
        )

        def initialize(connection: Connection, _batch_id: str) -> None:
            self._assert_project_snapshot(
                connection,
                project_id=project_id,
                book_id=book_id,
                revision=project_revision,
            )
            self._assert_script_snapshot(
                connection,
                project_id=project_id,
                script_id=script_id,
                revision=script_revision,
            )

        return self.jobs.create_batch(
            display_name="续写 · 生成脚本",
            specs=(
                JobSpec(
                    kind="continuation",
                    book_id=book_id,
                    analysis_run_id=(
                        str(project["source_run_id"])
                        if project["source_run_id"]
                        else None
                    ),
                    continuation_project_id=project_id,
                    config=config,
                    target_display={"continuationAction": "script"},
                    items=(
                        JobItemSpec(
                            page_id=None,
                            step_kinds=("continuation_generate_script",),
                        ),
                    ),
                ),
            ),
            idempotency_scope=idempotency_scope,
            idempotency_key=idempotency_key,
            idempotency_payload=idempotency_payload,
            transaction_initializer=initialize,
        )

    def create_pages_job(
        self,
        *,
        book_id: str,
        ordinals: Sequence[int] | None,
        idempotency_key: str,
    ) -> dict[str, object]:
        requested_ordinals = _selected_ordinals(ordinals)
        idempotency_scope = f"POST:createContinuationJob:{book_id}"
        idempotency_payload = {
            "kind": "pages",
            "ordinals": requested_ordinals,
        }
        replay = self.jobs.idempotency_replay(
            scope=idempotency_scope,
            key=idempotency_key,
            payload=idempotency_payload,
        )
        if replay is not None:
            return replay
        project = self._project(book_id)
        try:
            project_config = _public_project_config(
                _required_mapping_json(
                    project["payload_json"],
                    "continuation project",
                )
            )
        except (json.JSONDecodeError, TypeError, ValueError) as exc:
            raise InsightConflict(
                "continuation project snapshot is invalid; clear the project"
            ) from exc
        page_count = project_config["pageCount"]
        selected = requested_ordinals
        if selected is None:
            selected = list(range(1, page_count + 1))
        if selected[-1] > page_count:
            raise ValueError("continuation page ordinal is out of range")
        return self._create_plan_job(book_id, project, selected, idempotency_key, idempotency_payload)

    def create_chapter_job(self, *, book_id: str, idempotency_key: str) -> dict[str, object]:
        payload = {"kind": "chapter"}
        replay = self.jobs.idempotency_replay(
            scope=f"POST:createContinuationJob:{book_id}", key=idempotency_key, payload=payload,
        )
        if replay is not None:
            return replay
        project = self._project(book_id)
        config = _public_project_config(_required_mapping_json(project["payload_json"], "continuation project"))
        return self._create_plan_job(
            book_id, project, list(range(1, config["pageCount"] + 1)), idempotency_key, payload,
        )

    def _create_plan_job(self, book_id, project, selected, idempotency_key, idempotency_payload):
        config = self._config(book_id, project)
        project_id = str(project["id"])
        project_revision = int(project["revision"])
        chapter = idempotency_payload["kind"] == "chapter"
        with self.engine.connect() as connection:
            script = connection.execute(
                select(continuation_scripts).where(continuation_scripts.c.project_id == project_id)
            ).mappings().one_or_none()
            existing = {row["ordinal"]: row for row in _continuation_page_rows(connection, project_id)}
        if not chapter and (script is None or not script["content"].strip()):
            raise InsightConflict("generate or save a script first")
        script_id = str(script["id"]) if script else None
        script_revision = int(script["revision"]) if script else 0
        existing_targets, missing_targets, targets = [], [], []
        for ordinal in selected:
            row = existing.get(ordinal)
            target = {"pageId": str(row["id"]) if row else str(uuid.uuid4()),
                      "ordinal": ordinal, "baseRevision": row["revision"] if row else 1}
            targets.append(target)
            (existing_targets if row else missing_targets).append(target)
        config.update(
            {
                "continuationAction": idempotency_payload["kind"],
                "projectId": project_id,
                "script": str(script["content"]) if script else "",
                "targets": targets,
            }
        )
        if chapter:
            quality_steps = ("continuation_review_image",) + (
                "continuation_repair_image", "continuation_verify_image",
            ) * MAX_REVIEW_REDRAWS
            units = [
                ("continuation_generate_script", None),
                *(("continuation_generate_page", ordinal) for ordinal in selected),
                ("continuation_find_references", None),
                *(("continuation_generate_image", ordinal) for ordinal in selected),
                *((kind, ordinal) for ordinal in selected for kind in quality_steps),
            ]
            config["chapterUnits"] = [ordinal for _, ordinal in units]
            items = (JobItemSpec(page_id=None, step_kinds=tuple(kind for kind, _ in units)),)
        else:
            items = tuple(JobItemSpec(page_id=None, step_kinds=("continuation_generate_page",))
                          for _ in targets)

        def initialize(connection: Connection, _batch_id: str) -> None:
            self._assert_project_snapshot(
                connection,
                project_id=project_id,
                book_id=book_id,
                revision=project_revision,
            )
            self._assert_script_snapshot(
                connection,
                project_id=project_id,
                script_id=script_id,
                revision=script_revision,
            )
            if chapter and connection.scalar(select(jobs.c.id).where(
                jobs.c.continuation_project_id == project_id, jobs.c.status.in_(NONTERMINAL_JOB_STATUSES),
            ).limit(1)) is not None:
                raise InsightConflict("此草稿已有续写任务，请先完成或取消")
            self._assert_page_snapshots(
                connection,
                project_id=project_id,
                targets=existing_targets,
                ordinals=selected,
            )
            if missing_targets:
                connection.execute(
                    insert(continuation_pages),
                    [
                        {
                            "id": str(target["pageId"]),
                            "project_id": project_id,
                            "ordinal": int(target["ordinal"]),
                            "revision": 1,
                            "payload_json": _json(_empty_page_payload()),
                        }
                        for target in missing_targets
                    ],
                )
            self._assert_page_snapshots(
                connection,
                project_id=project_id,
                targets=targets,
                ordinals=selected,
            )

        return self.jobs.create_batch(
            display_name="续写 · 生成整话" if chapter else "续写 · 页面剧情",
            specs=(
                JobSpec(
                    kind="continuation",
                    book_id=book_id,
                    analysis_run_id=(
                        str(project["source_run_id"])
                        if project["source_run_id"]
                        else None
                    ),
                    continuation_project_id=project_id,
                    config=config,
                    target_display={"continuationAction": config["continuationAction"],
                                    **({"stepCount": len(units)} if chapter else {})},
                    items=items,
                ),
            ),
            idempotency_scope=f"POST:createContinuationJob:{book_id}",
            idempotency_key=idempotency_key,
            idempotency_payload=idempotency_payload,
            transaction_initializer=initialize,
        )

    def create_images_job(
        self,
        *,
        book_id: str,
        ordinals: Sequence[int] | None,
        idempotency_key: str,
        redraw: Mapping[str, Any] | None = None,
        review_fixes: bool = False,
        composition_guide: bool = True,
        art_direction: str = "",
    ) -> dict[str, object]:
        selected = _selected_ordinals(ordinals)
        idempotency_scope = f"POST:createContinuationJob:{book_id}"
        idempotency_payload = {
            "kind": "repair" if review_fixes else "images",
            "ordinals": selected,
            **({"redraw": dict(redraw)} if redraw else {}),
            **({"compositionGuide": False} if not composition_guide else {}),
            **({"artDirection": art_direction} if art_direction else {}),
        }
        replay = self.jobs.idempotency_replay(
            scope=idempotency_scope,
            key=idempotency_key,
            payload=idempotency_payload,
        )
        if replay is not None:
            return replay
        project = self._project(book_id)
        project_id = str(project["id"])
        project_revision = int(project["revision"])
        config = self._project_snapshot(book_id, project)
        with self.engine.connect() as connection:
            repairs = _review_repairs(connection, project_id, selected) if review_fixes else {}
            selected_for_job = list(repairs) if review_fixes else selected
            initial_references = _style_reference_ids(connection, project_id, config)
            config["initialReferenceAssetIds"] = initial_references
            # A source image or a redraw always uses the image-edit channel.
            config.update(self.settings.resolve_insight(
                book_id=book_id, scope="full",
                model_roles=("imageEdit",) if initial_references or redraw else ("imageEdit", "imageGen"),
            ))
            targets = _image_targets(
                connection, project_id, config, selected_for_job,
                lettering_by_page={ordinal: source["dialogue_layout_json"] is not None for ordinal, source in repairs.items()},
                composition_guide=composition_guide and redraw is None and not review_fixes,
            )
            for target in targets:
                if art_direction:
                    target["artDirection"] = art_direction
                    target["prompt"] = f"本次画法：{art_direction}\n\n{target['prompt']}"
                if review_fixes:
                    _apply_review_repair(target, repairs[target["ordinal"]])
            if redraw is not None:
                if len(targets) != 1 or set(redraw) != {"box", "instruction", "version"}:
                    raise ValueError("请选择一页和需要重绘的区域")
                target = targets[0]
                instruction = redraw["instruction"]
                if not isinstance(instruction, str) or not instruction.strip():
                    raise ValueError("请输入局部重绘说明")
                base_version = _positive_integer(redraw["version"], "version")
                source = connection.execute(select(
                    continuation_image_versions.c.asset_id, continuation_image_versions.c.dialogue_layout_json,
                    continuation_image_versions.c.generation_json,
                ).where(
                    continuation_image_versions.c.continuation_page_id == target["pageId"],
                    continuation_image_versions.c.is_active.is_(True),
                    continuation_image_versions.c.version == base_version,
                )).one_or_none()
                if source is None:
                    raise InsightConflict("当前采用的画面已更新，请重新框选")
                target["redraw"] = {"box": artwork_box(redraw["box"]), "instruction": instruction.strip(),
                                    "sourceId": source.asset_id, "version": base_version}
                if source.generation_json:
                    target["sourceGeneration"] = _load(source.generation_json)
                target.pop("lettering", None)
                if source.dialogue_layout_json is not None:
                    target["lettering"] = lettering_lines(_load(source.dialogue_layout_json))
        config.update(continuationAction="images", projectId=project_id, targets=targets)
        action = "repair" if review_fixes else "images"
        def initialize(connection: Connection, _batch_id: str) -> None:
            self._assert_project_snapshot(
                connection,
                project_id=project_id,
                book_id=book_id,
                revision=project_revision,
            )
            self._assert_page_snapshots(
                connection,
                project_id=project_id,
                targets=targets,
                ordinals=selected_for_job,
            )
            if review_fixes:
                _assert_no_review_job(connection, project_id, "repair")
                if _review_repairs(connection, project_id, selected_for_job) != repairs:
                    raise InsightConflict("审片结果已更新，请刷新后重绘")

        return self.jobs.create_batch(
            display_name="续写 · 按审片重绘" if review_fixes else (
                "续写 · 局部重绘" if redraw is not None else "续写 · 批量生图"
            ),
            specs=(
                JobSpec(
                    kind="continuation",
                    book_id=book_id,
                    analysis_run_id=(
                        str(project["source_run_id"])
                        if project["source_run_id"]
                        else None
                    ),
                    continuation_project_id=project_id,
                    config=config, target_display={"continuationAction": action},
                    items=tuple(
                        JobItemSpec(
                            page_id=None,
                            step_kinds=("continuation_generate_image",),
                            asset_inputs=_target_image_inputs(target),
                        )
                        for target in targets
                    ),
                ),
            ),
            idempotency_scope=idempotency_scope,
            idempotency_key=idempotency_key,
            idempotency_payload=idempotency_payload,
            transaction_initializer=initialize,
        )

    def create_review_job(
        self, *, book_id: str, ordinals: Sequence[int] | None, version: int | None, idempotency_key: str,
    ) -> dict[str, object]:
        selected = _selected_ordinals(ordinals)
        if version is not None and (selected is None or len(selected) != 1):
            raise ValueError("请为指定的画面版本选择一页")
        scope = f"POST:createContinuationJob:{book_id}"
        command = {"kind": "review", "ordinals": selected, "version": version}
        replay = self.jobs.idempotency_replay(scope=scope, key=idempotency_key, payload=command)
        if replay is not None:
            return replay
        project = self._project(book_id)
        project_id = str(project["id"])
        config = self._config(book_id, project)
        with self.engine.connect() as connection:
            targets = _review_targets(connection, project_id, config, selected, version)
        config.update(continuationAction="review", projectId=project_id, targets=targets)

        def initialize(connection: Connection, _batch_id: str) -> None:
            self._assert_project_snapshot(
                connection, project_id=project_id, book_id=book_id, revision=int(project["revision"]),
            )
            self._assert_page_snapshots(connection, project_id=project_id, targets=targets,
                                        ordinals=[target["ordinal"] for target in targets])
            _assert_no_review_job(connection, project_id, "review")

        return self.jobs.create_batch(
            display_name="续写 · 审片",
            specs=(JobSpec(
                kind="continuation", book_id=book_id, continuation_project_id=project_id,
                config=config, target_display={"continuationAction": "review"},
                items=tuple(JobItemSpec(page_id=None, step_kinds=("continuation_review_image",),
                                        asset_inputs=target["reviewInputs"]) for target in targets),
            ),),
            idempotency_scope=scope, idempotency_key=idempotency_key, idempotency_payload=command,
            transaction_initializer=initialize,
        )

    def create_reference_job(
        self, *, book_id: str, idempotency_key: str
    ) -> dict[str, object]:
        scope = f"POST:createContinuationJob:{book_id}"
        payload = {"kind": "references"}
        replay = self.jobs.idempotency_replay(
            scope=scope, key=idempotency_key, payload=payload
        )
        if replay is not None:
            return replay
        project = self._project(book_id)
        project_id = str(project["id"])
        config = self._config(book_id, project)
        with self.engine.connect() as connection:
            scene_references, page_snapshots = _reference_scenes(connection, project_id, config)
        if not scene_references:
            raise InsightConflict("请先生成有出场角色的分镜，已有参考图的角色会直接复用")
        config.update({
            "continuationAction": "references",
            "projectId": project_id,
            "referenceScenes": scene_references,
            "referencePlan": page_snapshots,
        })
        def initialize(connection: Connection, _batch_id: str) -> None:
            self._assert_project_snapshot(
                connection, project_id=project_id, book_id=book_id,
                revision=int(project["revision"]),
            )
            self._assert_page_snapshots(
                connection, project_id=project_id, targets=page_snapshots, ordinals=None,
            )
        return self.jobs.create_batch(
            display_name="续写 · 从原作找角色参考",
            specs=(JobSpec(
                kind="continuation", book_id=book_id, continuation_project_id=project_id,
                analysis_run_id=project["source_run_id"], config=config,
                target_display={"continuationAction": "references"},
                items=(JobItemSpec(
                    page_id=None,
                    step_kinds=("continuation_find_references",),
                ),),
            ),),
            idempotency_scope=scope, idempotency_key=idempotency_key,
            idempotency_payload=payload, transaction_initializer=initialize,
        )

    def create_export_job(
        self,
        *,
        book_id: str,
        output_format: str,
        idempotency_key: str,
        data_root: Path | None = None,
    ) -> dict[str, object]:
        if output_format not in {"zip", "pdf"}:
            raise ValueError("format must be zip or pdf")
        idempotency_scope = f"POST:createContinuationJob:{book_id}"
        idempotency_payload = {
            "kind": "export",
            "format": output_format,
        }
        replay = self.jobs.idempotency_replay(
            scope=idempotency_scope,
            key=idempotency_key,
            payload=idempotency_payload,
        )
        if replay is not None:
            return replay
        project = self._project(book_id)
        project_id = str(project["id"])
        project_revision = int(project["revision"])
        with self.engine.connect() as connection:
            lettering = connection.scalar(select(continuation_image_versions.c.id).join(
                continuation_pages, continuation_pages.c.id == continuation_image_versions.c.continuation_page_id,
            ).where(
                continuation_pages.c.project_id == project_id, continuation_image_versions.c.is_active.is_(True),
                continuation_image_versions.c.dialogue_layout_json.is_not(None),
            ).limit(1))
        pending_dialogue = []
        if data_root is not None and (lettering or _mapping(_load(project["payload_json"])).get("typesettingChapterId")):
            delivery = open_typesetting_chapter(self.engine, data_root, book_id, episode=project["episode"])
            pending_dialogue = delivery["pendingDialoguePages"]
        with self.engine.connect() as connection:
            project = connection.execute(select(continuation_projects).where(
                continuation_projects.c.id == project_id,
            )).mappings().one()
            images = continuation_export_images(connection, project)
        if not images:
            raise InsightConflict(
                "continuation has no active images to export"
            )
        config = {
            "executionMode": "sequential",
            "continuationAction": "export",
            "projectId": project_id,
            "format": output_format,
            "images": images,
        }

        def initialize(connection: Connection, _batch_id: str) -> None:
            self._assert_project_snapshot(
                connection,
                project_id=project_id,
                book_id=book_id,
                revision=project_revision,
            )
            current = connection.execute(select(continuation_projects).where(
                continuation_projects.c.id == project_id,
            )).mappings().one()
            current_images = continuation_export_images(connection, current)
            if current_images != images:
                raise InsightConflict(
                    "continuation images changed while the job was being created"
                )

        return self.jobs.create_batch(
            display_name=f"续写 · 导出 {output_format.upper()}",
            specs=(
                JobSpec(
                    kind="continuation",
                    book_id=book_id,
                    analysis_run_id=(
                        str(project["source_run_id"])
                        if project["source_run_id"]
                        else None
                    ),
                    continuation_project_id=project_id,
                    config=config,
                    target_display={"continuationAction": "export",
                                    **({"pendingDialoguePages": pending_dialogue} if pending_dialogue else {})},
                    items=(
                        JobItemSpec(
                            page_id=None,
                            step_kinds=("continuation_export",),
                            asset_inputs={
                                f"continuation_page_{image['ordinal']}": str(
                                    image["assetId"]
                                )
                                for image in images
                            },
                        ),
                    ),
                ),
            ),
            idempotency_scope=idempotency_scope,
            idempotency_key=idempotency_key,
            idempotency_payload=idempotency_payload,
            transaction_initializer=initialize,
        )

    def create_character_sheet_job(
        self,
        *,
        book_id: str,
        form_id: str,
        idempotency_key: str,
    ) -> dict[str, object]:
        if not isinstance(form_id, str) or not form_id:
            raise ValueError("formId is required")
        idempotency_scope = f"POST:createContinuationJob:{book_id}"
        idempotency_payload = {
            "kind": "character_sheet",
            "formId": form_id,
        }
        replay = self.jobs.idempotency_replay(
            scope=idempotency_scope,
            key=idempotency_key,
            payload=idempotency_payload,
        )
        if replay is not None:
            return replay
        with self.engine.connect() as connection:
            row = connection.execute(
                select(
                    continuation_character_forms,
                    continuation_characters.c.name.label("character_name"),
                    continuation_characters.c.revision.label(
                        "character_revision"
                    ),
                    continuation_characters.c.project_id,
                )
                .join(
                    continuation_characters,
                    continuation_characters.c.id
                    == continuation_character_forms.c.character_id,
                )
                .join(
                    continuation_projects,
                    continuation_projects.c.id
                    == continuation_characters.c.project_id,
                )
                .where(
                    continuation_character_forms.c.id == form_id,
                    continuation_projects.c.book_id == book_id,
                )
            ).mappings().one_or_none()
        if row is None:
            raise InsightNotFound("continuation character form not found")
        project = self._project(book_id)
        if row["project_id"] != project["id"]:
            raise InsightConflict("请选择当前话的角色造型")
        project_id = str(project["id"])
        project_revision = int(project["revision"])
        character_id = str(row["character_id"])
        character_revision = int(row["character_revision"])
        form_revision = int(row["revision"])
        try:
            form_payload = _required_mapping_json(
                row["payload_json"],
                "continuation form",
            )
        except (json.JSONDecodeError, TypeError, ValueError) as exc:
            raise InsightConflict(
                "continuation character form is invalid; delete and recreate it"
            ) from exc
        config = self._config(book_id, project)
        config.update(
            {
                "continuationAction": "character_sheet",
                "projectId": project_id,
                "formId": form_id,
                "baseFormRevision": form_revision,
                "characterName": str(row["character_name"]),
                "formName": str(row["name"]),
                "formPayload": form_payload,
                "referenceAssetId": row["reference_asset_id"],
            }
        )
        asset_inputs = (
            {"character_reference": str(row["reference_asset_id"])}
            if row["reference_asset_id"]
            else None
        )

        def initialize(connection: Connection, _batch_id: str) -> None:
            self._assert_project_snapshot(
                connection,
                project_id=project_id,
                book_id=book_id,
                revision=project_revision,
            )
            current = connection.execute(
                select(
                    continuation_character_forms.c.revision.label(
                        "form_revision"
                    ),
                    continuation_characters.c.id.label("character_id"),
                    continuation_characters.c.revision.label(
                        "character_revision"
                    ),
                    continuation_characters.c.project_id,
                )
                .join(
                    continuation_characters,
                    continuation_characters.c.id
                    == continuation_character_forms.c.character_id,
                )
                .where(continuation_character_forms.c.id == form_id)
            ).mappings().one_or_none()
            if (
                current is None
                or str(current["project_id"]) != project_id
                or str(current["character_id"]) != character_id
                or int(current["character_revision"]) != character_revision
                or int(current["form_revision"]) != form_revision
            ):
                raise InsightConflict(
                    "continuation character form changed while the job was being created"
                )

        return self.jobs.create_batch(
            display_name=(
                f"续写 · {row['character_name']} · {row['name']} 三视图"
            ),
            specs=(
                JobSpec(
                    kind="continuation",
                    book_id=book_id,
                    analysis_run_id=(
                        str(project["source_run_id"])
                        if project["source_run_id"]
                        else None
                    ),
                    continuation_project_id=project_id,
                    config=config,
                    target_display={"continuationAction": "character_sheet"},
                    items=(
                        JobItemSpec(
                            page_id=None,
                            step_kinds=(
                                "continuation_generate_character_sheet",
                            ),
                            asset_inputs=asset_inputs,
                        ),
                    ),
                ),
            ),
            idempotency_scope=idempotency_scope,
            idempotency_key=idempotency_key,
            idempotency_payload=idempotency_payload,
            transaction_initializer=initialize,
        )

    def _config(
        self,
        book_id: str,
        project: Mapping[str, Any],
    ) -> dict[str, Any]:
        return {
            **self.settings.resolve_insight(book_id=book_id, scope="full"),
            **self._project_snapshot(book_id, project),
        }

    def _project_snapshot(self, book_id: str, project: Mapping[str, Any]) -> dict[str, Any]:
        try:
            project_payload = _required_mapping_json(
                project["payload_json"],
                "continuation project",
            )
            project_config = _public_project_config(project_payload)
            source = _project_source(project_payload)
        except (json.JSONDecodeError, TypeError, ValueError) as exc:
            raise InsightConflict(
                "continuation project snapshot is invalid; clear the project"
            ) from exc
        with self.engine.connect() as connection:
            if "reading" in source and not _reading_matches(source["reading"], original_source_pages(connection, book_id)):
                raise InsightConflict("原图或页序已变更，请核对工程阅读笔记")
            _, fixed_references = _project_reference_catalog(connection, project["id"])
        return {
            "bookId": book_id,
            "sourceRunId": project["source_run_id"],
            "projectRevision": int(project["revision"]),
            "projectConfig": project_config,
            **source,
            "sceneReferences": fixed_references,
            **({"previousEpisode": project_payload["previousEpisode"]} if "previousEpisode" in project_payload else {}),
        }


class ContinuationAlgorithms(Protocol):
    def generate_script(
        self,
        *,
        context: Mapping[str, Any],
        config: Mapping[str, Any],
    ) -> str: ...

    def generate_page(
        self,
        *,
        ordinal: int,
        script: str,
        previous: Mapping[str, Any] | None,
        config: Mapping[str, Any],
    ) -> Mapping[str, Any]: ...

    def generate_image(
        self,
        *,
        prompt: str,
        reference_paths: Sequence[Path],
        config: Mapping[str, Any],
        size: str | None = None,
    ) -> bytes: ...


class DefaultContinuationAlgorithms:
    def generate_script(
        self,
        *,
        context: Mapping[str, Any],
        config: Mapping[str, Any],
    ) -> str:
        from src.backend_v2.insight.derived import ProviderDerivedAlgorithms

        prompt = (
            "本次只创作下一话漫画脚本。以资料截止处最后一个实际场景为起点，避开封面和预告。"
            "先核对在场人物、手中物品和未完成的行动，从下一步写起，不重演原作最后一页。"
            "回扣旧事时只让亲历或有依据知情的人提及，其他人可以发问。"
            "可以创作新情节，不编造原作回忆。场面说明始终用人物本名，区分真实身份与他人眼中的身份。"
            "围绕一个具体冲突推进，收尾由人物的选择自然造成。核对各页在场人物、动作、数量和位置是否前后相符。"
            "严格遵守指定页数和方向。方向为空时，根据人物尚未解决的矛盾自然构思。"
            "若给出了上一话已采用的结尾，接上该结尾的人物、事件和造型，不要重写已经发生的情节。"
            "先写全话共用的情节和画面要求，每页另起一段并用「第 N 页」作为段首。"
            "用角色名描述行动和对白，原作角色的发型、发饰与服装由参考图提供。"
            "剧情需要换装时说明换装发生在哪一页，不猜测原作人物的外观。输出 JSON："
            '{"script":"可供逐页拆解的完整脚本"}。\n\n'
            + _json({k: v for k, v in context.items() if k != "bookContext"})
        )
        def validate(result: object) -> str:
            if not isinstance(result, Mapping):
                raise ValueError("continuation script response is not JSON")
            script = result.get("script")
            if not isinstance(script, str) or not script.strip():
                raise ValueError("continuation script response is missing script")
            return script.strip()

        return ProviderDerivedAlgorithms._chat_json(
            prompt,
            source=context["bookContext"],
            config=config,
            validator=validate,
        )

    def generate_page(
        self,
        *,
        ordinal: int,
        script: str,
        previous: Mapping[str, Any] | None,
        config: Mapping[str, Any],
    ) -> Mapping[str, Any]:
        from src.backend_v2.insight.derived import ProviderDerivedAlgorithms

        previous_context = {key: previous[key] for key in ("storyText", "continuityText", "dialogueText", "scene", "outfitChanges")
                            if previous and key in previous}
        scene_names = list(dict.fromkeys(reference["scene"] for reference in config.get("sceneReferences", [])
                                         if reference["scene"]))
        prompt = (
            f"把续写脚本拆成第 {ordinal} 页。输出 JSON："
            '{"storyText":"...","continuityText":"...",'
            '"characters":["角色名称"],"scene":"场景名",'
            '"outfitChanges":{"角色名":"在本场明确换上的造型描述"},'
            '"readingOrder":"rtl","panels":[{"action":"本格镜头、人物动作、服装、道具",'
            '"frame":[左,上,右,下],"figures":[{"character":"角色名称","box":[左,上,右,下],"facing":"front"}],'
            '"dialogue":[{"speaker":"角色名","text":"原句","direction":"vertical",'
            '"box":[左,上,右,下]}]}]}。'
            "panels 是唯一的画格与对白安排，按阅读顺序逐格写镜头、动作和出场人物。"
            "同一格内按对白的先后排列，只在说话的那一格写一次原句。旁白和音效的 speaker 可留空。"
            "中文台词沿用脚本的简繁；横排写 horizontal，竖排写 vertical；"
            "格框、人物与对白框坐标都相对整页为 0 至 1000。画格之间留出白缝，大小按镜头节奏安排。"
            "figures 只写本格实际露脸或出现身体的角色，按从远到近填写；角色名与 characters 一致。"
            "人物框从可见头顶到身体末端。朝向用 front、back、left 或 right。无人时填空数组。"
            "若剧情确实安排了跨格的前景人物，以一个跨过格线的大框表示同一个人。"
            "对白框避开脸和格线。每句占独立气泡，位置与阅读顺序一致。无对白的格用空数组。"
            "并列画格与同排气泡默认从右向左，左向右时用 readingOrder=ltr。对白框坐标也按这个顺序安排。"
            "storyText 只概括本页剧情，continuityText 只写剧情承接，均为字符串。"
            "characters 只填写本页出场角色的名称字符串，无人出场时填空数组。"
            "同一场景的连续页复用上一页的 scene 名，确有换装才填写 outfitChanges，否则填空对象。"
            "角色发型、发饰、服装和用色留给本页参考图确定，避免在各字段复述或猜测。\n\n"
            + (f"返回已有场景时沿用对应名称：{_json(scene_names)}。\n" if scene_names else "")
            + f"上一页：{_json(previous_context)}\n\n脚本：{_script_for_page(script, ordinal)}"
        )
        return ProviderDerivedAlgorithms._chat_json(
            prompt,
            config=config,
            validator=lambda result: _storyboard_payload(result, generated=True),
        )

    def generate_image(
        self,
        *,
        prompt: str,
        reference_paths: Sequence[Path],
        config: Mapping[str, Any],
        size: str | None = None,
    ) -> bytes:
        from src.shared.ai_image_transport import ImageGenClient

        section = "imageEdit" if reference_paths else "imageGen"
        provider_config = frozen_image_gen_config(config, section)
        image_options = {}
        if (size and provider_config.provider == "openai"
                and provider_config.model.startswith(("gpt-image-", "chatgpt-image-"))):
            image_options["size"] = size

        async def execute() -> bytes:
            async with ImageGenClient(
                provider=provider_config.provider,
                api_key=provider_config.api_key,
                model=provider_config.model,
                base_url=provider_config.base_url,
                timeout_seconds=provider_config.timeout_seconds,
                transport_retries=provider_config.transport_retries,
                business_retries=provider_config.business_retries,
                stream=True,
            ) as client:
                if reference_paths:
                    return await client.edit(prompt, reference_paths, **image_options)
                return await client.generate(prompt, **image_options)

        return asyncio.run(execute())


class ContinuationWorkerService:
    def __init__(
        self,
        *,
        data_root: Path,
        engine: Engine,
        jobs: JobQueueRepository,
        algorithms: ContinuationAlgorithms | None = None,
    ) -> None:
        self.engine = engine
        self.jobs = jobs
        self.storage = AssetStorageService(data_root, engine)
        self.derived = InsightDerivedRepository(engine)
        self.credentials = SettingsRepository(engine)
        self.algorithms = algorithms or DefaultContinuationAlgorithms()

    def _chapter_stage(self, config, step, action):
        """Feed saved outputs of an earlier step to the same single-stage handlers."""
        project_id = config["projectId"]
        ordinal = config["chapterUnits"][int(step["stepOrdinal"]) - 1]
        with self.engine.connect() as connection:
            ContinuationCommandService._assert_project_snapshot(
                connection, project_id=project_id, book_id=config["bookId"], revision=config["projectRevision"],
            )
            if action in {"script", "pages"}:
                script = connection.execute(select(continuation_scripts).where(
                    continuation_scripts.c.project_id == project_id,
                )).mappings().one_or_none()
                if action == "script":
                    if script and script["content"].strip():
                        return None
                    return {**config, "baseScriptRevision": script["revision"] if script else 0}
                target = next(target for target in config["targets"] if target["ordinal"] == ordinal)
                current = connection.execute(select(continuation_pages).where(
                    continuation_pages.c.id == target["pageId"],
                )).mappings().one()
                payload = _validated_page_payload(_mapping(_load(current["payload_json"])))
                if payload.get("status") == "ready" and payload["storyText"] and not payload.get("staleReason"):
                    return None
                if script is None or not script["content"].strip():
                    raise JobConflict("整话任务缺少已保存的脚本")
                return {**config, "script": script["content"], "targets": [target]}
            if action == "references":
                groups, snapshots = _reference_scenes(connection, project_id, config)
                if not groups:
                    return None
                return {**config, "referenceScenes": groups, "referencePlan": snapshots}
            if action in {"review", "repair", "verify"}:
                target = _chapter_quality_target(connection, config, ordinal, action, storage=self.storage)
                return {**config, "targets": [target]} if target else None
            active = connection.scalar(select(continuation_image_versions.c.id).join(
                continuation_pages, continuation_pages.c.id == continuation_image_versions.c.continuation_page_id,
            ).where(
                continuation_pages.c.project_id == project_id, continuation_pages.c.ordinal == ordinal,
                continuation_image_versions.c.is_active.is_(True),
            ))
            if active:
                return None
            targets = _image_targets(connection, project_id, config, [ordinal])
            if targets[0]["payload"].get("staleReason"):
                raise JobConflict("分镜在整话任务运行期间已更新，请重新继续")
            return {**config, "targets": targets}

    def _bind_quality_inputs(self, fence, step, version, inputs):
        # Chapter steps share one item. Freeze each review or repair with its own asset roles.
        prefix = f"quality_{step['stepOrdinal']:06d}_{version}_"
        frozen = self.jobs.bind_explicit_item_inputs(
            fence, item_id=str(step["itemId"]), role_prefix=prefix,
            assets_by_role={prefix + role: asset for role, asset in inputs.items()},
        )
        return {role.removeprefix(prefix): asset for role, asset in frozen.items()}

    def _finish_quality_error(self, fence, step, ordinal, label, error):
        checkpoint = {"ordinal": ordinal, "qualityError": type(error).__name__}
        self.jobs.complete_step(fence, step_id=str(step["stepId"]), checkpoint=checkpoint)
        log_result(f"第 {ordinal} 页{label}未完成，保留当前画面", (error,))
        return {**checkpoint, "__already_published__": True}

    def handle(
        self,
        fence: AttemptFence,
        step: Mapping[str, Any],
    ) -> Mapping[str, Any]:
        if not isinstance(step.get("config"), Mapping):
            raise JobConflict("continuation job configuration is invalid")
        raw_config = dict(step["config"])
        kind = str(step["stepKind"])
        if kind in {"continuation_generate_script", "continuation_generate_page"}:
            credential_sections = ("chat",)
        elif kind in {"continuation_find_references", "continuation_review_image", "continuation_verify_image"}:
            credential_sections = ("vlm",)
        elif kind in {
            "continuation_generate_character_sheet",
            "continuation_generate_image",
            "continuation_repair_image",
        }:
            credential_sections = ()
        elif kind == "continuation_export":
            credential_sections = ()
        else:
            raise JobConflict(f"unsupported continuation step: {kind}")
        expected_action = {
            "continuation_generate_script": "script",
            "continuation_generate_page": "pages",
            "continuation_generate_character_sheet": "character_sheet",
            "continuation_generate_image": "images",
            "continuation_find_references": "references",
            "continuation_review_image": "review",
            "continuation_repair_image": "repair",
            "continuation_verify_image": "verify",
            "continuation_export": "export",
        }[kind]
        chapter = raw_config.get("continuationAction") == "chapter"
        if chapter:
            prepared_config = self._chapter_stage(raw_config, step, expected_action)
            if prepared_config is None:
                checkpoint = {"reused": True}
                self.jobs.complete_step(fence, step_id=str(step["stepId"]), checkpoint=checkpoint)
                return {"__already_published__": True, **checkpoint}
            raw_config = {**prepared_config, "continuationAction": expected_action}
        elif raw_config.get("continuationAction") != expected_action:
            raise JobConflict("continuation job action does not match its step")
        project_id = raw_config.get("projectId")
        if not isinstance(project_id, str) or not project_id:
            raise JobConflict("continuation projectId is invalid")
        config = (
            self._with_credentials(
                raw_config,
                section_names=credential_sections,
            )
            if credential_sections
            else raw_config
        )
        if kind == "continuation_generate_script":
            base_script_revision = config.get("baseScriptRevision")
            if (
                isinstance(base_script_revision, bool)
                or not isinstance(base_script_revision, int)
                or base_script_revision < 0
            ):
                raise JobConflict("continuation script revision is invalid")
            context = self._script_context(config)
            content = self.algorithms.generate_script(
                context=context,
                config=config,
            )
            checkpoint: dict[str, Any] = {}

            def publish(connection: Connection) -> None:
                checkpoint.update(
                    {
                        "projectId": config["projectId"],
                        "scriptRevision": (
                            ContinuationRepository.insert_script_result(
                                connection,
                                project_id=project_id,
                                base_revision=base_script_revision,
                                content=content,
                            )
                        ),
                    }
                )

        elif kind == "continuation_generate_page":
            target = _continuation_job_target(config, step)
            script = config.get("script")
            if not isinstance(script, str) or not script.strip():
                raise JobConflict("continuation script snapshot is invalid")
            try:
                target_ordinal = _positive_integer(
                    target.get("ordinal"),
                    "continuation target ordinal",
                )
                target_revision = _positive_integer(
                    target.get("baseRevision"),
                    "continuation target revision",
                )
            except ValueError as exc:
                raise JobConflict(str(exc)) from exc
            page_id = target.get("pageId")
            if not isinstance(page_id, str) or not page_id:
                raise JobConflict("continuation target pageId is invalid")
            with self.engine.connect() as connection:
                current = connection.execute(
                    select(continuation_pages).where(
                        continuation_pages.c.id == page_id
                    )
                ).mappings().one_or_none()
                if current is not None:
                    existing = _validated_page_payload(
                        _mapping(_load(current["payload_json"]))
                    )
                    previous = connection.execute(
                        select(continuation_pages.c.payload_json).where(
                            continuation_pages.c.project_id
                            == current["project_id"],
                            continuation_pages.c.ordinal
                            == target_ordinal - 1,
                        )
                    ).scalar_one_or_none()
                else:
                    existing = None
                    previous = None
            if current is None or int(current["revision"]) != target_revision:
                payload = None
                skipped = True
                skip_reason = "page_changed_before_generation"
            elif (
                existing is not None
                and existing.get("status") == "ready"
                and existing.get("storyText")
                and not existing.get("staleReason")
            ):
                payload = existing
                skipped = True
                skip_reason = "existing_page_content"
            else:
                payload = _validated_page_payload(
                    self.algorithms.generate_page(
                        ordinal=target_ordinal,
                        script=script,
                        previous=(
                            _validated_page_payload(
                                _mapping(_load(previous))
                            )
                            if previous
                            else None
                        ),
                        config=config,
                    )
                )
                if existing and existing.get("characterFormIds"):
                    payload["characterFormIds"] = existing["characterFormIds"]
                skipped = False
                skip_reason = None
            checkpoint = {}

            def publish(connection: Connection) -> bool:
                if skipped:
                    checkpoint.update(
                        {
                            "continuationPageId": page_id,
                            "ordinal": target_ordinal,
                            "skipped": True,
                            "reason": skip_reason,
                        }
                    )
                    return False
                current_revision = connection.execute(
                    select(continuation_pages.c.revision).where(
                        continuation_pages.c.id == page_id
                    )
                ).scalar_one_or_none()
                if current_revision != target_revision:
                    checkpoint.update(
                        {
                            "continuationPageId": page_id,
                            "ordinal": target_ordinal,
                            "skipped": True,
                            "reason": "page_edited_during_generation",
                        }
                    )
                    return False
                if payload is None:
                    raise JobConflict(
                        "continuation page result is missing before publication"
                    )
                revision = ContinuationRepository.insert_page_result(
                    connection,
                    page_id=page_id,
                    base_revision=target_revision,
                    payload=payload,
                )
                checkpoint.update(
                    {
                        "continuationPageId": page_id,
                        "ordinal": target_ordinal,
                        "pageRevision": revision,
                        "skipped": False,
                    }
                )
                return True
        elif kind == "continuation_generate_character_sheet":
            form_id = config.get("formId")
            character_name = config.get("characterName")
            form_name = config.get("formName")
            form_payload = config.get("formPayload")
            base_form_revision = config.get("baseFormRevision")
            if (
                not isinstance(form_id, str)
                or not form_id
                or not isinstance(character_name, str)
                or not character_name
                or not isinstance(form_name, str)
                or not form_name
                or not isinstance(form_payload, Mapping)
                or isinstance(base_form_revision, bool)
                or not isinstance(base_form_revision, int)
                or base_form_revision < 1
            ):
                raise JobConflict("continuation character form snapshot is invalid")
            reference_paths: list[Path] = []
            reference_asset_id = config.get("referenceAssetId")
            if reference_asset_id is not None and (
                not isinstance(reference_asset_id, str)
                or not reference_asset_id
            ):
                raise JobConflict("character form reference asset is invalid")
            if reference_asset_id:
                with self.engine.connect() as connection:
                    relative_path = connection.execute(
                        select(assets.c.relative_path).where(
                            assets.c.id == reference_asset_id
                        )
                    ).scalar_one_or_none()
                if relative_path is None:
                    raise JobConflict(
                        "character form reference asset is missing"
                    )
                reference_paths.append(
                    self.storage.resolve_relative_path(
                        str(relative_path)
                    )
                )
            prompt = (
                "生成同一角色同一形态的正面、侧面、背面三视图角色设定图。"
                "保持服装、发型、配色和比例一致，表情和站姿自然放松，使用干净背景。\n"
                f"角色：{character_name}\n"
                f"形态：{form_name}\n"
                f"设定：{_json(dict(form_payload))}"
            )
            image_bytes = self.algorithms.generate_image(
                prompt=prompt,
                reference_paths=reference_paths,
                config=self._with_credentials(config, section_names=("imageEdit" if reference_paths else "imageGen",)),
            )
            asset, thumbnail_asset = self._publish_generated_image(image_bytes)
            checkpoint = {}

            def publish(connection: Connection) -> None:
                changed = connection.execute(
                    update(continuation_character_forms)
                    .where(
                        continuation_character_forms.c.id == form_id,
                        continuation_character_forms.c.revision
                        == base_form_revision,
                    )
                    .values(
                        revision=base_form_revision + 1,
                        updated_at=utcnow(),
                    )
                )
                if changed.rowcount != 1:
                    raise JobConflict(
                        "character form changed before sheet publication"
                    )
                version = _insert_form_image_version(connection, form_id, asset.id, thumbnail_asset.id)
                checkpoint.update(
                    {
                        "formId": form_id,
                        "formRevision": base_form_revision + 1,
                        "version": version,
                        "assetId": asset.id,
                        "thumbnailAssetId": thumbnail_asset.id,
                    }
                )
        elif kind in {"continuation_generate_image", "continuation_repair_image"}:
            target = _continuation_job_target(config, step)
            auto_repair = kind == "continuation_repair_image"
            page_id = target.get("pageId")
            try:
                target_ordinal = _positive_integer(
                    target.get("ordinal"),
                    "continuation target ordinal",
                )
                target_revision = _positive_integer(
                    target.get("baseRevision"),
                    "continuation target revision",
                )
                target_payload = _validated_page_payload(
                    _mapping(target.get("payload"))
                )
                project_config = _validated_project_config(
                    _mapping(config.get("projectConfig"))
                )
            except (TypeError, ValueError) as exc:
                raise JobConflict(
                    "continuation image snapshot is invalid"
                ) from exc
            if not isinstance(page_id, str) or not page_id:
                raise JobConflict("continuation target pageId is invalid")
            with self.engine.connect() as connection:
                current = _page_with_artwork(connection, page_id)
            image_skipped = current is None or current["revision"] != target_revision
            checkpoint = {}
            generation = None
            expected_size = None
            if image_skipped:
                asset = None
                thumbnail_asset = None
            else:
                reference_asset_ids = target.get("referenceAssetIds")
                if reference_asset_ids is None:
                    reference_asset_ids = self._reference_window_asset_ids(
                        project_id=project_id,
                        before_ordinal=target_ordinal,
                        count=project_config["styleReferencePages"],
                        initial_asset_ids=config.get("initialReferenceAssetIds", []),
                    )
                if (
                    not isinstance(reference_asset_ids, list)
                    or any(
                        not isinstance(value, str) or not value
                        for value in reference_asset_ids
                    )
                ):
                    raise JobConflict(
                        "continuation image reference snapshot is invalid"
                    )
                redraw = target.get("redraw")
                image_inputs = _target_image_inputs({
                    **target, "referenceAssetIds": [] if redraw and auto_repair else reference_asset_ids,
                })
                if auto_repair:
                    frozen_references = self._bind_quality_inputs(fence, step, target["repairOf"], image_inputs)
                else:
                    frozen_references = self.jobs.bind_explicit_item_inputs(
                        fence, item_id=str(step["itemId"]), assets_by_role=image_inputs,
                        role_prefix=f"continuation_reference_{target_ordinal:06d}_" if chapter else None,
                    )
                reference_paths = [
                    self.storage.resolve_relative_path(
                        str(frozen_references[role]["relative_path"])
                    )
                    for role in sorted(frozen_references) if role.startswith("continuation_reference_")
                ]
                prompt = base_prompt = target.get("prompt", target_payload["finalPrompt"])
                guide_asset_id = target.get("guideAssetId")
                panel_redraw = False
                if redraw:
                    source = self.storage.resolve_relative_path(
                        str(frozen_references[f"continuation_redraw_{target_ordinal:06d}"]["relative_path"]),
                    )
                    panel_redraw = redraw.get("wholePanel", False)
                    if panel_redraw:
                        issue, = target["repairIssues"]
                        panel = target_payload["panels"][issue["panel"] - 1]
                        prompt = ("画出一格新的漫画。第 1 张只规定这一格的画幅。第 2 张是同一页中已画好的其他格，"
                                  "用来参考角色、服装、道具、绘画风格和已经画对的动作。"
                                  "选用能清楚看见指定动作的新机位，人物朝向和镜头按本格需要重构。"
                                  "只输出第 1 张画幅里的完整单格，去掉草图编号。")
                        if shot := issue.get("replacementShot"):
                            prompt += f"\n本格的新镜头：{shot}"
                        else:
                            prompt += f"\n本格剧情：{panel['action']}\n要解决的连续性问题：{issue['message']}"
                        lines = panel["dialogue"]
                        if lines:
                            reading_order = target.get("artworkReadingOrder") or target_payload.get("readingOrder")
                            direction = "从左到右" if reading_order == "ltr" else "从右到左"
                            if "lettering" in target:
                                speakers = "、".join(line["speaker"] or "旁白" for line in lines)
                                prompt += f"\n留 {len(lines)} 个空白气泡，{direction}依次是：{speakers}。"
                            else:
                                prompt += f"\n按{direction}逐句排入以下对白。\n{dialogue_text(lines)}"
                        else:
                            prompt += "\n本格无对白。"
                    else:
                        prompt = ("局部修整第 1 张图。保持输入裁片的朝向、比例、绘画笔触和现有分格，"
                                  "只改说明指出的部位，输出同构图的完整裁片。")
                        if auto_repair:
                            prompt += "第 2 张是同一整页，用来核对其他格中的动作和道具，只输出第 1 张裁片。"
                            reference_paths = [source]
                        prompt += "\n" + redraw["instruction"]
                    generation = _redraw_generation(target.get("sourceGeneration"))
                else:
                    if target.get("drawGuide"):
                        width, height = map(int, target["imageSize"].split("x"))
                        guide = self.storage.publish_bytes(
                            guide_png(target_payload["panels"], (width, height)), extension="png", mime_type="image/png",
                            width=width, height=height,
                        )
                        role = f"continuation_guide_{target_ordinal:06d}"
                        bound_guide = self.jobs.bind_explicit_item_inputs(
                            fence, item_id=str(step["itemId"]), assets_by_role={role: guide.id},
                            role_prefix=role,
                        )[role]
                        guide_asset_id = str(bound_guide["id"])
                        reference_paths.insert(0, self.storage.resolve_relative_path(str(bound_guide["relative_path"])))
                        reference_asset_ids = [guide_asset_id, *reference_asset_ids]
                    if scene_page_id := target.get("sceneAnchorPageId"):
                        with self.engine.connect() as connection:
                            anchor_id = connection.scalar(select(continuation_image_versions.c.asset_id).where(
                                continuation_image_versions.c.continuation_page_id == scene_page_id,
                                continuation_image_versions.c.is_active.is_(True),
                            ))
                        role = f"continuation_scene_{target_ordinal:06d}"
                        scene_input = {role: anchor_id} if anchor_id and anchor_id not in reference_asset_ids else {}
                        anchor = self.jobs.bind_explicit_item_inputs(
                            fence, item_id=str(step["itemId"]), assets_by_role=scene_input, role_prefix=role,
                        )
                        if role in anchor:
                            reference_asset_ids = [*reference_asset_ids, anchor[role]["id"]]
                            reference_paths.append(self.storage.resolve_relative_path(str(anchor[role]["relative_path"])))
                            prompt += (
                                "\n\n最后一张是同一场景已采用的画面，参考空间关系和道具外形。"
                                "人物、物品的位置及状态按本页分镜推进，画风以原稿为准。"
                            )
                    base_prompt = prompt
                    if "repairOf" in target:
                        if "plannedPanelCount" not in target:
                            raise JobConflict("旧审片使用画面编号，请重新审片后重绘")
                        repair_role = f"continuation_repair_{target_ordinal:06d}"
                        if repair_role in frozen_references:
                            repair_source = frozen_references[repair_role]
                            reference_paths.append(self.storage.resolve_relative_path(
                                str(repair_source["relative_path"]),
                            ))
                            if auto_repair and repair_source["width"] and repair_source["height"]:
                                expected_size = (repair_source["width"], repair_source["height"])
                            prompt += "\n\n最后一张是待修画面。保留未涉及的构图、人物、造型、色彩及已有的正确对白。"
                        prompt += "\n\n只修正下列问题，以前面的分镜作为交付要求。"
                        if target.get("recomposePanel"):
                            prompt += "局部修改未修好动作，可以为问题画格改用能清楚表现该动作的机位，保留其他画格。"
                        if "lettering" not in target:
                            prompt += "需要改字的气泡，先去掉错误文字，再逐字写入分镜中的原句。"
                        prompt += "\n" + _repair_instruction(target["repairIssues"], include_evidence=auto_repair)
                try:
                    if redraw:
                        with tempfile.TemporaryDirectory(prefix="saber-continuation-") as temporary:
                            crop = Path(temporary) / "selection.png"
                            if panel_redraw:
                                reference = Path(temporary) / "context.png"
                                context = omit_panel_from_reference(source, redraw["box"], reference)
                                width, height = context[2] - context[0], context[3] - context[1]
                                crop.write_bytes(guide_png([{"frame": [20, 20, 980, 980], "figures": [], "dialogue": []}],
                                                           (width, height)))
                                reference_paths = [reference]
                            else:
                                context = redraw_input(source, redraw["box"], crop)
                            edited = self.algorithms.generate_image(
                                prompt=prompt, reference_paths=[crop, *reference_paths],
                                config=self._with_credentials(config, section_names=("imageEdit",)),
                            )
                        image_bytes = paste_redraw(source, redraw["box"], context, edited)
                    else:
                        image_bytes = self.algorithms.generate_image(
                            prompt=prompt,
                            reference_paths=reference_paths,
                            config=self._with_credentials(config, section_names=("imageEdit" if reference_paths else "imageGen",)),
                            size=target.get("imageSize"),
                        )
                        if current["relative_path"] and not auto_repair:
                            prior = self.storage.resolve_relative_path(current["relative_path"])
                            # Keep a different composition as a candidate without stretching or discarding it.
                            if fitted := fit_page_image(BytesIO(image_bytes), prior):
                                image_bytes = fitted.read()
                    asset, thumbnail_asset = self._publish_generated_image(image_bytes, expected_size=expected_size)
                except _QUALITY_MODEL_ERRORS + (UnidentifiedImageError,) as exc:
                    if not auto_repair:
                        raise
                    return self._finish_quality_error(fence, step, target_ordinal, "自动重绘", exc)
                if not redraw or auto_repair:
                    generation = {"prompt": prompt, "referenceAssetIds": reference_asset_ids,
                                  "imageSize": target.get("imageSize"),
                                  "dialogueText": target.get("artworkDialogue", target_payload["dialogueText"]),
                                  "readingOrder": target.get("artworkReadingOrder") or target_payload.get("readingOrder", "rtl")}
                    if guide_asset_id:
                        generation["guideAssetId"] = guide_asset_id
                    for key in ("plannedPanelCount", "artDirection"):
                        if key in target:
                            generation[key] = target[key]
                    if "repairOf" in target:
                        generation.update(repairOf=target["repairOf"], basePrompt=base_prompt)
                    if auto_repair:
                        generation.update(autoRepairRevision=target_revision, repairFrom=target["repairFrom"])
                        if redraw:
                            generation["repairRegion"] = {"box": redraw["box"], "wholePanel": panel_redraw}

            def publish(connection: Connection) -> bool:
                if image_skipped:
                    checkpoint.update(
                        {
                            "continuationPageId": page_id,
                            "skipped": True,
                            "reason": "page_prompt_changed_before_generation",
                        }
                    )
                    return auto_repair
                current_revision = connection.execute(
                    select(continuation_pages.c.revision).where(
                        continuation_pages.c.id == page_id
                    )
                ).scalar_one_or_none()
                if current_revision != target_revision:
                    checkpoint.update(
                        {
                            "continuationPageId": page_id,
                            "skipped": True,
                            "reason": "page_prompt_changed_during_generation",
                        }
                    )
                    return auto_repair
                if asset is None or thumbnail_asset is None:
                    raise JobConflict(
                        "continuation image result is missing before publication"
                    )
                checkpoint.update(_insert_image_version(
                    connection, page_id, asset.id, thumbnail_asset.id,
                    _json(target["lettering"]) if "lettering" in target else None,
                    generation,
                ))
                checkpoint["thumbnailAssetId"] = thumbnail_asset.id
                return True
        elif kind in {"continuation_review_image", "continuation_verify_image"}:
            target = _continuation_job_target(config, step)
            target_ordinal = target["ordinal"]
            if chapter:
                inputs = self._bind_quality_inputs(fence, step, target["reviewVersion"], target["reviewInputs"])
            else:
                inputs = self.jobs.bind_explicit_item_inputs(
                    fence, item_id=str(step["itemId"]), assets_by_role=target["reviewInputs"],
                )
            images = [self.storage.resolve_relative_path(str(inputs[role]["relative_path"])).read_bytes()
                      for role in sorted(inputs)]
            recipe = target.get("reviewRecipe")
            previous = target.get("comparisonSource")
            try:
                issues = review_page(
                    images, image_roles=target["reviewRoles"],
                    production_prompt=recipe["prompt"] if recipe else target["reviewPrompt"],
                    planned_panel_count=recipe["plannedPanelCount"] if recipe else 0,
                    editable_dialogue=target["reviewEditable"], config=config,
                    **({"repair_issues": previous["issues"]} if previous else {}),
                )
            except _QUALITY_MODEL_ERRORS as exc:
                if not chapter:
                    raise
                return self._finish_quality_error(fence, step, target_ordinal, "重绘复审" if previous else "自动审片", exc)
            checkpoint = {"ordinal": target_ordinal, "version": target["reviewVersion"], "issues": issues}
            review = {"issues": issues}
            if recipe:
                review.update(plannedPanelCount=recipe["plannedPanelCount"], basis=_review_basis(recipe))
            if chapter:
                review["autoReviewRevision"] = target["baseRevision"]

            def publish(connection: Connection) -> bool:
                now = utcnow()
                if previous:
                    checkpoint["adopted"] = not any(issue["severity"] == "blocking" for issue in issues) and _comparison_is_current(
                        connection, previous["id"], target["baseRevision"], config["projectRevision"],
                    )
                    if checkpoint["adopted"]:
                        review["autoReviewRevision"] += 1
                changed = connection.execute(update(continuation_image_versions).where(
                    continuation_image_versions.c.id == target["reviewVersionId"],
                ).values(review_json=_json(review), updated_at=now))
                if changed.rowcount != 1:
                    checkpoint.update(skipped=True, reason="review_version_changed")
                    return chapter
                if checkpoint.get("adopted"):
                    _activate_image_version(connection, target["pageId"], target["reviewVersionId"], now)
                return True
        elif kind == "continuation_find_references":
            groups = config.get("referenceScenes")
            legacy_inputs = groups is None
            if groups is None:
                groups = [{"start": 1, "cast": config["referenceCast"], "sources": config["referenceSources"],
                           "scene": config["referenceScene"]}]
            prepared = []
            recognized = set()
            for group in groups:
                changing = group["scene"].get("outfits", {})
                names_to_find = [name for name in group["cast"] if name not in recognized or name in changing]
                if not names_to_find:
                    continue
                self.jobs.assert_attempt_active(fence)
                prefix = "source_" if legacy_inputs else f"source_{group['start']}_"
                names = {entry["pageNumber"]: f"{prefix}{entry['pageNumber']}"
                         for entry in group["sources"]}
                inputs = self.jobs.bind_explicit_item_inputs(
                    fence, item_id=str(step["itemId"]),
                    assets_by_role={names[entry["pageNumber"]]: entry["assetId"] for entry in group["sources"]},
                    role_prefix=prefix,
                )
                images = {number: self.storage.resolve_relative_path(str(inputs[role]["relative_path"])).read_bytes()
                          for number, role in names.items()}
                regions = find_character_regions(
                    images=list(images.values()), page_numbers=list(images),
                    characters=names_to_find, scene=group["scene"], config=config,
                )
                recognized.update(region["name"] for region in regions)
                prepared.extend(
                    (group, region, *self._publish_generated_image(crop_character_reference(
                        images[region["pageNumber"]], region["box"],
                    )))
                    for region in regions
                )
            checkpoint = {}

            def publish(connection: Connection) -> None:
                ContinuationCommandService._assert_project_snapshot(
                    connection, project_id=project_id, book_id=config["bookId"],
                    revision=config["projectRevision"],
                )
                ContinuationCommandService._assert_page_snapshots(
                    connection, project_id=project_id, targets=config["referencePlan"], ordinals=None,
                )
                characters, current = _character_reference_catalog(connection, project_id)
                added = []
                for group, region, asset, thumbnail in prepared:
                    name = region["name"]
                    character = group["cast"][name]
                    current_character = characters.get(name)
                    if not current_character or not current_character["enabled"] or current_character["id"] != character:
                        continue
                    form_name = f"原作第 {region['pageNumber']} 页"
                    if group["start"] > 1:
                        form_name += f" · 第 {group['start']} 页场景"
                    outfit = group["scene"].get("outfits", {}).get(name)
                    if outfit:
                        form_name += f" · {outfit[:20]}"
                    form_id = connection.execute(
                        select(continuation_character_forms.c.id).where(
                            continuation_character_forms.c.character_id == character,
                            continuation_character_forms.c.name == form_name,
                        )
                    ).scalar_one_or_none()
                    if form_id:
                        continue
                    connection.execute(insert(continuation_character_forms).values(
                        id=str(uuid.uuid4()), character_id=character, name=form_name,
                        reference_asset_id=asset.id, reference_thumbnail_asset_id=thumbnail.id,
                        payload_json=_json({
                            "description": region["appearance"],
                            "sourcePage": region["pageNumber"], "sourceBox": region["box"],
                            "sceneStart": group["start"],
                            **({"sceneOutfit": outfit} if outfit else {}),
                        }),
                        created_at=utcnow(), updated_at=utcnow(),
                    ))
                    added.append({"name": name, "sourcePage": region["pageNumber"]})
                checkpoint["references"] = added
        elif kind == "continuation_export":
            output_format = config.get("format")
            raw_images = config.get("images")
            if output_format not in {"zip", "pdf"}:
                raise JobConflict("continuation export format is invalid")
            if not isinstance(raw_images, list) or not raw_images:
                raise JobConflict("continuation export image snapshot is invalid")
            images: list[dict[str, Any]] = []
            for value in raw_images:
                if not isinstance(value, Mapping) or set(value) != {
                    "ordinal",
                    "assetId",
                }:
                    raise JobConflict(
                        "continuation export image snapshot is invalid"
                    )
                try:
                    ordinal = _positive_integer(
                        value["ordinal"],
                        "continuation export ordinal",
                    )
                except ValueError as exc:
                    raise JobConflict(str(exc)) from exc
                asset_id = value["assetId"]
                if not isinstance(asset_id, str) or not asset_id:
                    raise JobConflict(
                        "continuation export assetId is invalid"
                    )
                images.append({"ordinal": ordinal, "assetId": asset_id})
            if len({image["ordinal"] for image in images}) != len(images):
                raise JobConflict(
                    "continuation export image ordinals must be unique"
                )
            output = self._build_export(
                images=images,
                output_format=output_format,
            )
            try:
                asset = self.storage.publish_stream(
                    output,
                    extension=output_format,
                    mime_type=(
                        "application/zip"
                        if output_format == "zip"
                        else "application/pdf"
                    ),
                )
            finally:
                output.close()
            checkpoint = {}

            def publish(connection: Connection) -> None:
                connection.execute(
                    insert(job_artifacts).values(
                        job_id=fence.job_id,
                        kind="continuation_export",
                        asset_id=asset.id,
                        expires_at=utcnow() + timedelta(hours=24),
                    )
                )
                checkpoint.update(
                    {
                        "assetId": asset.id,
                        "format": output_format,
                        "expiresInSeconds": 86400,
                    }
                )
        else:
            raise JobConflict(f"unsupported continuation step: {kind}")
        self.jobs.complete_step(
            fence,
            step_id=str(step["stepId"]),
            checkpoint=checkpoint,
            publisher=publish,
        )
        if kind == "continuation_generate_script":
            log_result(
                "续写脚本生成结果",
                str(content).splitlines(),
            )
        elif kind == "continuation_generate_page":
            if checkpoint.get("skipped"):
                log_result(
                    "续写页面方案已跳过",
                    (f"原因：{checkpoint.get('reason', '页面状态已变化')}",),
                )
            elif payload is not None:
                log_result(
                    f"第 {target_ordinal} 页续写方案",
                    json_details(payload),
                )
        elif kind == "continuation_generate_character_sheet":
            log_result(
                "角色设定图生成完成",
                (
                    f"角色：{character_name}",
                    f"形态：{form_name}",
                    f"版本：{checkpoint.get('version')}",
                ),
            )
        elif kind in {"continuation_generate_image", "continuation_repair_image"}:
            if checkpoint.get("skipped"):
                log_result(
                    "续写图片已跳过",
                    (f"原因：{checkpoint.get('reason', '页面状态已变化')}",),
                )
            else:
                log_result(
                    f"第 {target_ordinal} 页{'自动重绘' if auto_repair else '续写图片生成'}完成",
                    (f"版本：{checkpoint.get('version')}",),
                )
        elif kind == "continuation_find_references":
            log_result("原作角色参考", json_details(checkpoint))
        elif kind == "continuation_review_image":
            log_result(f"第 {target_ordinal} 页审片完成", (f"发现 {len(issues)} 项待核对内容",))
        elif kind == "continuation_verify_image":
            log_result(f"第 {target_ordinal} 页复审完成", ("已采用重绘版" if checkpoint.get("adopted") else "保留当前画面",))
        elif kind == "continuation_export":
            log_result(
                "续写作品导出完成",
                (
                    f"格式：{output_format.upper()}",
                    f"图片：{len(images)} 张",
                ),
            )
        return {**checkpoint, "__already_published__": True}

    def _reference_window_asset_ids(
        self,
        *,
        project_id: str,
        before_ordinal: int,
        count: int,
        initial_asset_ids: Sequence[str],
    ) -> list[str]:
        with self.engine.connect() as connection:
            rows = list(
                connection.execute(
                    select(continuation_image_versions.c.asset_id)
                    .join(
                        continuation_pages,
                        continuation_pages.c.id
                        == continuation_image_versions.c.continuation_page_id,
                    )
                    .where(
                        continuation_pages.c.project_id == project_id,
                        continuation_pages.c.ordinal < before_ordinal,
                        continuation_image_versions.c.is_active.is_(True),
                    )
                    .order_by(continuation_pages.c.ordinal.desc())
                    .limit(count)
                ).scalars()
            )
            if len(rows) < count:
                existing_ids = (
                    {
                        str(asset_id)
                        for asset_id in connection.execute(
                            select(assets.c.id).where(
                                assets.c.id.in_(tuple(initial_asset_ids))
                            )
                        ).scalars()
                    }
                    if initial_asset_ids
                    else set()
                )
                selected = [
                    asset_id
                    for asset_id in reversed(initial_asset_ids)
                    if asset_id in existing_ids
                ][: count - len(rows)]
                rows.extend(selected)
        return [str(asset_id) for asset_id in reversed(rows)]

    def _publish_generated_image(self, payload: bytes, *, expected_size: tuple[int, int] | None = None):
        image_info = _image_info(payload)
        if expected_size is not None and (image_info["width"], image_info["height"]) != expected_size:
            raise ValueError("自动重绘的尺寸与原画不同")
        thumbnail = _thumbnail_image(payload)
        asset = self.storage.publish_bytes(
            payload,
            extension=image_info["extension"],
            mime_type=image_info["mimeType"],
            width=image_info["width"],
            height=image_info["height"],
        )
        thumbnail_asset = self.storage.publish_bytes(
            thumbnail["bytes"],
            extension="webp",
            mime_type="image/webp",
            width=thumbnail["width"],
            height=thumbnail["height"],
        )
        return asset, thumbnail_asset

    def _build_export(
        self,
        *,
        images: Sequence[Mapping[str, Any]],
        output_format: str,
    ):
        with self.engine.connect() as connection:
            asset_ids = tuple(
                str(value["assetId"]) for value in images
            )
            paths = {
                str(asset_id): str(relative_path)
                for asset_id, relative_path in connection.execute(
                    select(assets.c.id, assets.c.relative_path).where(
                        assets.c.id.in_(asset_ids)
                    )
                )
            } if asset_ids else {}
            rows = list(
                (
                    int(value["ordinal"]),
                    paths.get(str(value["assetId"])),
                )
                for value in images
            )
        if not rows or any(relative_path is None for _, relative_path in rows):
            raise JobConflict("frozen continuation export image is missing")
        temporary = tempfile.TemporaryFile()
        if output_format == "zip":
            with zipfile.ZipFile(
                temporary,
                mode="w",
                compression=zipfile.ZIP_DEFLATED,
            ) as archive:
                for ordinal, relative_path in rows:
                    path = self.storage.resolve_relative_path(
                        str(relative_path)
                    )
                    archive.write(
                        path,
                        arcname=f"page_{int(ordinal):03d}{path.suffix}",
                    )
        else:
            from PIL import Image
            from reportlab.pdfgen import canvas

            document = canvas.Canvas(temporary)
            for _ordinal, relative_path in rows:
                path = self.storage.resolve_relative_path(
                    str(relative_path)
                )
                with Image.open(path) as source:
                    width, height = source.size
                document.setPageSize((width, height))
                document.drawImage(
                    str(path),
                    0,
                    0,
                    width=width,
                    height=height,
                    preserveAspectRatio=True,
                )
                document.showPage()
            document.save()
        temporary.seek(0)
        return temporary

    def _script_context(self, config: Mapping[str, Any]) -> dict[str, Any]:
        try:
            source = _project_source(config)
            project_config = _validated_project_config(
                _mapping(config.get("projectConfig"))
            )
        except (TypeError, ValueError) as exc:
            raise JobConflict(
                "continuation analysis snapshot is invalid"
            ) from exc
        book_id = config.get("bookId")
        if not isinstance(book_id, str) or not book_id:
            raise JobConflict("continuation bookId is invalid")
        source_page = project_config.get("sourcePage")
        originals = []
        if source_page is not None or "reading" in source:
            with self.engine.connect() as connection:
                originals = original_source_pages(connection, book_id)
        if "reading" in source:
            context = _reading_context(source["reading"], source_page, originals)
        else:
            frozen_inputs = source["analysisInputs"]
            snapshot = self.derived.snapshot(book_id=book_id, frozen_inputs=frozen_inputs)
            if (snapshot.fingerprint != source["analysisInputFingerprint"]
                    or list(snapshot.result_ids) != [value["resultId"] for value in frozen_inputs]):
                raise JobConflict("continuation analysis snapshot changed")
            context = _story_context(self.derived, snapshot, source_page, originals)
        return {
            "direction": project_config["direction"],
            "pageCount": project_config["pageCount"],
            "bookContext": context["content"],
            **({"sourcePage": source_page} if source_page is not None else {}),
            **({"previousEpisode": config["previousEpisode"]} if "previousEpisode" in config else {}),
            **({"场景和道具": [
                {key: reference[key] for key in ("kind", "scene", "name")}
                for reference in config["sceneReferences"]
            ]} if config.get("sceneReferences") else {}),
        }

    def _with_credentials(
        self,
        config: Mapping[str, Any],
        *,
        section_names: Sequence[str],
    ) -> dict[str, Any]:
        try:
            return self.credentials.resolve_credential_sections(
                config,
                section_names,
            )
        except LookupError as exc:
            raise JobConflict(
                "continuation credential version is missing"
            ) from exc


def _script_for_page(script: str, ordinal: int) -> str:
    headings = list(re.finditer(r"(?m)^[ \t]*(?:#{1,6}[ \t]*)?第[ \t]*(\d+)[ \t]*页(?=[ \t:：｜|—-]|$)", script))
    numbers = [int(heading[1]) for heading in headings]
    if len(numbers) < 2 or numbers != sorted(set(numbers)) or ordinal not in numbers:
        return script
    index = numbers.index(ordinal)
    end = headings[index + 1].start() if index + 1 < len(headings) else len(script)
    return "\n\n".join(part for part in (script[:headings[0].start()].strip(),
                                         script[headings[index].start():end].strip()) if part)


def _uses_reading(payload):
    return "reading" in payload and "analysisInputs" not in payload


def _reading_sections(value):
    if not isinstance(value, list) or not value:
        raise ValueError("sections must contain reading notes")
    previous = 0
    for section in value:
        if not isinstance(section, dict) or set(section) != {"endPage", "text"}:
            raise ValueError("each section needs endPage and text")
        if _positive_integer(section["endPage"], "endPage") <= previous:
            raise ValueError("section endPage must increase")
        if not isinstance(section["text"], str) or not section["text"].strip():
            raise ValueError("reading text must not be empty")
        previous = section["endPage"]
    return value


def _project_source(payload):
    if _uses_reading(payload):
        reading = _mapping(payload["reading"])
        _reading_sections(reading.get("sections"))
        if not _is_sha256(reading.get("fingerprint")):
            raise ValueError("invalid reading fingerprint")
        return {"reading": reading}
    fingerprint = payload.get("analysisInputFingerprint")
    if not _is_sha256(fingerprint):
        raise ValueError("analysisInputFingerprint must be SHA-256")
    return {"analysisInputs": _validated_analysis_inputs(payload.get("analysisInputs")),
            "analysisInputFingerprint": fingerprint}


def _originals_fingerprint(pages):
    return sha256(_json(pages).encode("utf-8")).hexdigest()


def _reading_matches(reading, originals):
    through = reading["sections"][-1]["endPage"]
    return _originals_fingerprint(originals[:through]) == reading["fingerprint"]


def _reading_excerpt(payload):
    cutoff = payload.get("sourcePage")
    return [s for s in payload.get("reading", {}).get("sections", [])
            if not cutoff or s["endPage"] <= cutoff]


def _reading_context(reading, source_page, originals):
    if not _reading_matches(reading, originals):
        raise InsightConflict("阅读笔记对应的原图或页序已变更，请重新核对原稿")
    through = source_page or reading["sections"][-1]["endPage"]
    start, parts = 1, []
    for section in reading["sections"]:
        end = section["endPage"]
        if end > through:
            break
        parts.append(f"【原作第 {start}–{end} 页】\n{section['text']}")
        start = end + 1
    if start != through + 1:
        raise InsightConflict("承接页与笔记范围不一致，请核对原稿并按承接页拆分笔记")
    content = "\n\n".join(parts)
    return {"pageCount": through, "content": content, "tokenCount": book_context.count_tokens(content)}


def _story_context(derived, snapshot, source_page, originals):
    through = None
    if source_page is not None:
        if source_page > len(originals):
            raise InsightConflict("找不到选定的原作承接页")
        page_id = originals[source_page - 1]["pageId"]
        through = next((p["pageNumber"] for p in snapshot.pages if p["pageId"] == page_id), None)
        if through is None:
            raise InsightConflict("选定的原作承接页尚未完成分析")
        if through == snapshot.pages[-1]["pageNumber"]:
            through = None
    return derived.book_context(snapshot, through_page=through)


def _missing_prerequisites(
    *,
    analysis_ready: bool,
    timeline: Mapping[str, Any] | None,
) -> list[str]:
    missing: list[str] = []
    if not analysis_ready:
        missing.append("analysis")
    if timeline is None:
        missing.append("timeline")
    return missing


def _mapping(value: object) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError("continuation JSON value must be an object")
    return dict(value)


def _continuation_image_prompt(
    payload: Mapping[str, Any], references: Mapping[str, Sequence[str]],
    *, editable: bool = False, outfits: Mapping[str, str] | None = None, with_guide: bool = False,
    cast_names: Mapping[str, str] | None = None,
) -> str:
    panels = payload.get("panels")
    dialogue = payload["dialogueText"].strip()
    characters = "、".join(payload["characters"])
    lines = ["绘制一页漫画。以当前分镜、角色和对白为准，沿用参考图的画风。"]
    if panels:
        first_side, next_side = ("左", "右") if payload.get("readingOrder") == "ltr" else ("右", "左")
        lines.append(f"全页恰好 {len(panels)} 格。按下列格号从上到下画，并列画格从{first_side}向{next_side}阅读。")
        if dialogue and not editable:
            lines.append(
                "同一格的气泡按分镜中对白出现的先后顺序排，从上排读到下排。"
                "按气泡位置安排说话人站位，构图服从本页的阅读方向。"
            )
        sections = [
            ("场景", payload.get("scene", "")),
            ("逐格分镜", describe_panels(
                panels, editable=editable, first_side=first_side, next_side=next_side,
                with_guide=with_guide, cast_names=cast_names or {},
            )),
            ("出场角色", characters),
        ]
    else:
        story = payload["storyText"].strip()
        notes = payload.get("drawingNotes", "" if story else payload["finalPrompt"]).strip()
        if not story and not notes:
            return ""
        sections = [
            ("本页分镜", story), ("本页对白", dialogue if not editable else ""),
            ("出场角色", characters), ("绘制说明", notes),
        ]
    if with_guide:
        labels = figure_labels(panels)
        lines.append(
            "第 1 张是本页构图草图。黑线固定分格和留白，P 编号是画格阅读顺序。"
            "红色剪影固定每个角色的出场、相对站位、大小和前后遮挡。"
            "跨出格线的剪影是一整个人物，按草图画在格线前。"
            "蓝色椭圆是每句对白对应的气泡，按格号和句子编号阅读，两个相接的椭圆仍是两个气泡。"
            "清稿中只保留相应的画格、角色和对白气泡，去除所有示意色、草图文字和编号。"
        )
        if labels:
            lines.append("草图里的人物编号对应：" + "、".join(f"{label}＝{name}" for name, label in labels.items()) + "。")
    if references:
        purpose = "；".join(
            f"第{index}张：{'、'.join(labels)}"
            for index, labels in enumerate(references.values(), 2 if with_guide else 1)
        )
        lines.append(
            f"参考图用途（按输入顺序）：{purpose}。"
            "画风参考不照搬对白、分格和人物。造型图用来认人，神态和动作按当前画格来。"
        )
    if outfits:
        lines.append(
            "本页服装设定：" + _json(outfits) + "。这些人物用造型图辨认五官、发型及发饰，衣着以本页设定为准。"
        )
    if editable:
        lines.append(
            "整页不生成对白文字。按下列坐标留干净空白气泡，文字由排版编辑器添加。"
            "坐标是相对整页左上到右下 0–1000 的气泡内部，画面无需显示坐标。"
            "有尾气泡只指向本格可见的发言人，无尾框保持封闭。"
        )
        if not panels:
            lines.append(_json([line["box"] for line in payload["lettering"]]))
    elif dialogue:
        lines.append(
            "直接在画面中排入给定的对白。每句只在指定画格和人物的气泡中出现一次，气泡尾巴指向说话人。"
            "气泡内只印指定原句。逐字照写，保留简体、繁体和标点，不翻译或转换字形。"
            "不要印人物名、格号、对白序号或参考图里的文字，不增删、重复或留下空泡。"
            "背景标牌用图案表现，只有分镜明确给出文字时才写。"
        )
    lines.extend(f"{label}：{value}" for label, value in sections if value)
    return "\n\n".join(lines)


def _continuation_page_rows(connection: Connection, project_id: str) -> list[Mapping[str, Any]]:
    return connection.execute(select(continuation_pages).where(
        continuation_pages.c.project_id == project_id,
    ).order_by(continuation_pages.c.ordinal)).mappings().all()


def _scene_pages(rows, characters, forms):
    """Resolve the same identities for the cast, clothing and dialogue on each page."""
    aliases = {name: _load(row["aliases_json"]) for name, row in characters.items() if row["enabled"]}
    scene, start = "", 1
    for row in rows:
        try:
            payload = _validated_page_payload(_required_mapping_json(row["payload_json"], "continuation page"))
        except (TypeError, ValueError) as exc:
            raise InsightConflict("continuation page data is invalid; clear the project") from exc
        label = payload.get("scene", scene)
        if label != scene or payload.get("outfitChanges"):
            scene, start = label, int(row["ordinal"])
        requested = set(payload["characters"])
        requested.update(payload.get("outfitChanges", {}))
        for panel in payload.get("panels", ()):
            requested.update(figure["character"] for figure in panel.get("figures", ()))
            requested.update(line["speaker"] for line in panel["dialogue"] if line["speaker"])
        yield row, payload, start, match_cast_names(list(requested), aliases, with_reference=forms)


def _outfit_changes(payload, names):
    changes = payload.get("outfitChanges", {})
    return {names.get(name.casefold(), name): outfit for name, outfit in changes.items()}


def _project_reference_catalog(connection, project_id):
    refs = continuation_project_reference_assets
    rows = connection.execute(select(refs.c.asset_id, refs.c.is_style, refs.c.scene_references_json).where(
        refs.c.project_id == project_id,
    ).order_by(refs.c.ordinal))
    styles, scoped = [], []
    for asset_id, is_style, stored in rows:
        if is_style:
            styles.append(asset_id)
        if stored:
            scoped.extend(_load(stored))
    return styles, scoped


def _reference_originals(connection, config):
    """Use the exact artwork bound to the project, not today's page at the same offset."""
    through = config["projectConfig"].get("sourcePage")
    if "analysisInputs" not in config:
        originals = original_source_pages(connection, config["bookId"])
        if "reading" in config and not _reading_matches(config["reading"], originals):
            return []
        return originals[:through]
    inputs = [p for p in config["analysisInputs"] if through is None or p["pageNumber"] <= through]
    result = analysis_page_results.c
    images = dict(connection.execute(select(result.id, result.source_asset_id).where(
        result.id.in_([p["resultId"] for p in inputs]),
    )).all())
    return [{"pageId": p["pageId"], "pageNumber": p["pageNumber"], "assetId": images[p["resultId"]]}
            for p in inputs if p["resultId"] in images]


def _style_reference_ids(connection, project_id, config, originals=None) -> list[str]:
    project_config = config["projectConfig"]
    count = project_config["styleReferencePages"]
    selected = connection.execute(select(continuation_project_reference_assets.c.asset_id).where(
        continuation_project_reference_assets.c.project_id == project_id,
        continuation_project_reference_assets.c.is_style.is_(True),
    ).order_by(continuation_project_reference_assets.c.ordinal).limit(count)).scalars().all()
    if len(selected) == count:
        return list(selected)
    if originals is None:
        originals = _reference_originals(connection, config)
    return list(dict.fromkeys([*selected, *(page["assetId"] for page in reversed(originals))]))[:count]


def _reference_descriptions(characters, cast):
    return {
        name: description for name in cast
        if (description := _load(characters[name]["payload_json"]).get("description"))
    }


def _reference_scenes(connection, project_id, config):
    rows = _continuation_page_rows(connection, project_id)
    snapshots = [
        {"pageId": str(row["id"]), "ordinal": row["ordinal"], "baseRevision": row["revision"]}
        for row in rows
    ]
    characters, forms = _character_reference_catalog(connection, project_id)
    scenes = {}
    for _, payload, start, names in _scene_pages(rows, characters, forms):
        group = scenes.setdefault(start, {"cast": {}, "stories": [], "outfits": {}})
        if payload["storyText"] and len(group["stories"]) < 3:
            group["stories"].append(payload["storyText"])
        for name, outfit in _outfit_changes(payload, names).items():
            if name in names.values():
                group["outfits"][name] = outfit
        for _, role in _page_cast(payload, characters, forms, names, start):
            name = role["name"]
            outfit = group["outfits"].get(name)
            already_matched = any(form.get("sceneStart") == start and form.get("sceneOutfit") == outfit
                                  for form in forms.get(name.casefold(), ()))
            if role["characterId"] and (
                outfit and not already_matched or
                not role["activeFormId"]
            ):
                group["cast"][name] = role["characterId"]
    groups = []
    through = config["projectConfig"].get("sourcePage")
    originals = _reference_originals(connection, config)
    style = _style_reference_ids(connection, project_id, config, originals)
    analyses = None
    for start, group in scenes.items():
        if not group["cast"]:
            continue
        if "analysisInputs" in config and (group["outfits"] or start > 1):
            if analyses is None:
                analyses = InsightDerivedRepository._snapshot(
                    connection, book_id=config["bookId"], frozen_inputs=config["analysisInputs"],
                ).pages
            alternate_sources = [
                form["sourcePage"]
                for name in group["outfits"] if name in group["cast"]
                for form in forms.get(name.casefold(), ())
                if "sourcePage" in form and not form.get("preferred")
            ]
            numbers = scene_source_numbers(
                analyses, list(group["outfits"].values()) or group["stories"], through,
                known_outfit_pages=alternate_sources,
            )
        else:
            numbers = []
        sources = source_reference_pages(originals, style, scene_pages=numbers)
        if sources:
            groups.append({
                "start": start, "cast": group["cast"], "sources": sources,
                "scene": {
                    "direction": config["projectConfig"]["direction"],
                    "story": group["stories"], "outfits": group["outfits"],
                    "characterDescriptions": _reference_descriptions(characters, group["cast"]),
                },
            })
    return groups, snapshots


def _reference_image_size(connection, style: Sequence[str]) -> str | None:
    if not style:
        return None
    width, height = connection.execute(
        select(assets.c.width, assets.c.height).where(assets.c.id == style[0])
    ).one()
    if not width or not height:
        return None
    if width > height:
        return "1536x1024"
    if width == height:
        return "1024x1024"
    return DEFAULT_GUIDE_SIZE


def _image_targets(connection, project_id, config, selected=None, *, lettering_by_page=None, composition_guide=True):
    wanted = set(selected) if selected is not None else None
    rows = _continuation_page_rows(connection, project_id)
    page_ids = {row["ordinal"]: str(row["id"]) for row in rows}
    if wanted is not None and wanted.difference(page_ids):
        raise ValueError("continuation page ordinal is out of range")
    style = config.get("initialReferenceAssetIds")
    if style is None:
        style = _style_reference_ids(connection, project_id, config)
    image_size = _reference_image_size(connection, style)
    characters, forms = _character_reference_catalog(connection, project_id)
    continuation_asset = config.get("previousEpisode", {}).get("assetId")
    targets = []
    outfits = {}
    for row, payload, scene_start, names in _scene_pages(rows, characters, forms):
        # Resolve aliases before carrying changes forward, including pages outside this batch.
        outfits.update(_outfit_changes(payload, names))
        ordinal = int(row["ordinal"])
        if wanted is not None and ordinal not in wanted:
            continue
        references = {asset: ["画风参考，只取笔触、线条和色调"] for asset in style}
        if continuation_asset and ordinal == 1:
            references.setdefault(continuation_asset, []).append("上一话已采用的末页，仅用来延续画面和场景")
        scene = payload.get("scene", "").casefold()
        fixed_location = False
        for ref in config.get("sceneReferences", []):
            if ref["scene"] and ref["scene"].casefold() != scene:
                continue
            if ref["kind"] == "location":
                purpose = f"固定地点「{ref['name']}」，仅在分镜发生于该地点时参考地标和空间布置"
                fixed_location = fixed_location or bool(ref["scene"])
            else:
                purpose = f"固定道具「{ref['name']}」，只在本页分镜要求出现时使用"
            references.setdefault(ref["assetId"], []).append(purpose)
        page_outfits = {}
        for requested, role in _page_cast(payload, characters, forms, names, scene_start):
            chosen = next((form for form in forms.get(role["name"].casefold(), ())
                           if form["formId"] == role["activeFormId"]), None)
            if chosen:
                label = f"{role['name']}的造型「{chosen['name']}」"
                if requested != role["name"]:
                    label += f"（分镜名：{requested}）"
                references.setdefault(chosen["assetId"], []).append(label)
            outfit = outfits.get(role["name"]) or (chosen and chosen.get("sceneOutfit"))
            if outfit:
                page_outfits[role["name"] if chosen else requested] = outfit
        editable = (lettering_by_page or {}).get(ordinal, config["projectConfig"].get("editableDialogue", False))
        editable = editable and "lettering" in payload
        with_guide = composition_guide and bool(payload.get("panels")) and bool(config.get("imageEdit", {}).get("provider"))
        if with_guide:
            payload["panels"] = composition_panels(
                payload["panels"], reading_order=payload["readingOrder"], characters=payload["characters"],
            )
        prompt = _continuation_image_prompt(
            payload, references, editable=editable, outfits=page_outfits, with_guide=with_guide, cast_names=names,
        )
        if not prompt:
            raise InsightConflict(f"第 {ordinal} 页需要分镜或绘制说明")
        scene_anchor_page_id = page_ids.get(scene_start) if scene and scene_start < ordinal and not fixed_location else None
        targets.append({
            "pageId": str(row["id"]), "ordinal": ordinal, "baseRevision": int(row["revision"]),
            "payload": payload, "prompt": prompt, "referenceAssetIds": list(references),
            "plannedPanelCount": len(payload.get("panels", ())),
            **({"drawGuide": True} if with_guide else {}),
            **({"imageSize": image_size or DEFAULT_GUIDE_SIZE} if with_guide or image_size else {}),
            **({"sceneAnchorPageId": scene_anchor_page_id} if scene_anchor_page_id else {}),
            **({"lettering": payload["lettering"]} if editable else {}),
        })
        if wanted is not None and len(targets) == len(wanted):
            break
    if not targets:
        raise InsightConflict("continuation has no pages to illustrate")
    return targets


def _page_with_artwork(connection: Connection, page_id: str) -> Mapping[str, Any] | None:
    pages, versions = continuation_pages, continuation_image_versions
    return connection.execute(select(
        pages.c.project_id, pages.c.revision, pages.c.payload_json, versions.c.version,
        versions.c.dialogue_layout_json, versions.c.generation_json, assets.c.relative_path,
    ).select_from(pages.outerjoin(
        versions, (versions.c.continuation_page_id == pages.c.id) & versions.c.is_active.is_(True),
    ).outerjoin(assets, assets.c.id == versions.c.asset_id)).where(pages.c.id == page_id)).mappings().one_or_none()


def _redraw_generation(previous):
    """Retain the source drawing recipe without claiming another automatic repair."""
    if previous:
        return {key: value for key, value in previous.items()
                if key not in {"repairOf", "repairFrom", "autoRepairRevision", "repairRegion"}}


def _form_upload_scope(form_id: str, as_version: bool) -> str:
    operation = "importContinuationFormImage" if as_version else "uploadContinuationReference"
    return f"POST:{operation}:{form_id}"


def _insert_form_image_version(connection, form_id, asset_id, thumbnail_id, *, adopted=False):
    versions = continuation_form_image_versions
    version = connection.scalar(select(func.coalesce(func.max(versions.c.version), 0) + 1).where(
        versions.c.form_id == form_id,
    ))
    now = utcnow()
    connection.execute(insert(versions).values(
        id=str(uuid.uuid4()), form_id=form_id, asset_id=asset_id, thumbnail_asset_id=thumbnail_id,
        version=version, is_adopted=adopted, created_at=now, updated_at=now,
    ))
    return version


def _insert_image_version(connection, page_id, asset_id, thumbnail_id, layout_json, generation):
    versions = continuation_image_versions
    last, adopted = connection.execute(select(func.max(versions.c.version), func.max(versions.c.is_active))
        .where(versions.c.continuation_page_id == page_id)).one()
    version = (last or 0) + 1
    now = utcnow()
    connection.execute(insert(versions).values(
        id=str(uuid.uuid4()), continuation_page_id=page_id, version=version, is_active=not adopted,
        asset_id=asset_id, thumbnail_asset_id=thumbnail_id, dialogue_layout_json=layout_json,
        generation_json=_json(generation) if generation is not None else None, created_at=now, updated_at=now,
    ))
    return {"continuationPageId": page_id, "version": version, "assetId": asset_id}


def _activate_image_version(connection: Connection, page_id: str, version_id: str, now: datetime) -> None:
    connection.execute(update(continuation_image_versions).where(
        continuation_image_versions.c.continuation_page_id == page_id,
        continuation_image_versions.c.is_active.is_(True),
    ).values(is_active=False, updated_at=now))
    connection.execute(update(continuation_image_versions).where(
        continuation_image_versions.c.id == version_id,
    ).values(is_active=True, updated_at=now))
    connection.execute(update(continuation_pages).where(
        continuation_pages.c.id == page_id,
    ).values(revision=continuation_pages.c.revision + 1))


def _comparison_is_current(connection, source_id, page_revision, project_revision):
    return connection.scalar(select(continuation_image_versions.c.id).join(
        continuation_pages, continuation_pages.c.id == continuation_image_versions.c.continuation_page_id,
    ).join(continuation_projects, continuation_projects.c.id == continuation_pages.c.project_id).where(
        continuation_image_versions.c.id == source_id,
        continuation_image_versions.c.is_active.is_(True),
        continuation_pages.c.revision == page_revision,
        continuation_projects.c.revision == project_revision,
    )) is not None


def _project_page_versions(connection, project_id, *, ordinal=None):
    versions = continuation_image_versions
    statement = select(
        versions, continuation_pages.c.ordinal.label("page_ordinal"), continuation_pages.c.revision.label("page_revision"),
    ).join(
        continuation_pages, continuation_pages.c.id == versions.c.continuation_page_id,
    ).where(continuation_pages.c.project_id == project_id).order_by(continuation_pages.c.ordinal)
    if ordinal is not None:
        statement = statement.where(continuation_pages.c.ordinal == ordinal)
    return connection.execute(statement).mappings().all()


def _generation(row):
    return _mapping(_load(row["generation_json"])) if row["generation_json"] else {}


def _drawing_recipe(target, version):
    generation = _generation(version)
    if "plannedPanelCount" in generation:
        return {
            "prompt": generation.get("basePrompt", generation["prompt"]),
            "plannedPanelCount": generation["plannedPanelCount"],
            "referenceAssetIds": generation["referenceAssetIds"],
            "imageSize": generation.get("imageSize"),
            **({"artDirection": generation["artDirection"]} if "artDirection" in generation else {}),
            **({"guideAssetId": generation["guideAssetId"]} if "guideAssetId" in generation else {}),
        }
    # Older recipes can contain layout instructions from two different storyboards.
    return {
        "prompt": target["prompt"],
        "plannedPanelCount": target["plannedPanelCount"],
        "referenceAssetIds": target["referenceAssetIds"],
        "imageSize": generation.get("imageSize") or target.get("imageSize"),
    }


def _review_basis(recipe: Mapping[str, Any]) -> str:
    return sha256(_json(recipe).encode()).hexdigest()


def _review_result(row) -> dict[str, Any]:
    return _mapping(_load(row["review_json"])) if row["review_json"] else {}


def _public_review(row) -> dict[str, Any]:
    result = _review_result(row)
    if "issues" in result:
        result["issues"] = [{key: value for key, value in issue.items() if key not in {"repairBox", "replacementShot"}}
                            for issue in result["issues"]]
    return {key: result[key] for key in ("issues", "plannedPanelCount") if key in result}


def _reviewed_blockers(row):
    result = _review_result(row)
    if "basis" not in result:
        return []
    return [issue for issue in result["issues"] if issue["severity"] == "blocking"]


def _chapter_quality_target(connection, config, ordinal, action, *, storage):
    project_id = config["projectId"]
    versions = _project_page_versions(connection, project_id, ordinal=ordinal)
    source = next((row for row in versions if row["is_active"]), None)
    if source is None:
        return None
    revision = source["page_revision"]
    reviewed = _review_result(source).get("autoReviewRevision") == revision
    if action == "review":
        return None if reviewed else _review_targets(connection, project_id, config, [ordinal], source["version"])[0]
    if not reviewed or not _reviewed_blockers(source):
        return None

    recipes = [(row, _generation(row)) for row in versions]
    candidate = max(
        (row for row, recipe in recipes if recipe.get("repairOf") == source["version"]
         and recipe.get("autoRepairRevision") == revision),
        key=lambda row: row["version"], default=None,
    )
    pending = candidate is not None and not _review_result(candidate)
    if action == "verify":
        if not pending:
            return None
        previous_version = _generation(candidate).get("repairFrom")
        previous = next((row for row in versions if row["version"] == previous_version), source)
        return _review_targets(connection, project_id, config, [ordinal], candidate["version"],
                               compare_with=source, before_repair=previous)[0]

    if pending or sum("repairOf" in recipe for _, recipe in recipes) >= MAX_REVIEW_REDRAWS:
        return None
    target, = _image_targets(
        connection, project_id, config, [ordinal], composition_guide=False,
        lettering_by_page={ordinal: source["dialogue_layout_json"] is not None},
    )
    if target["payload"].get("staleReason"):
        return None
    before = candidate if candidate is not None and _reviewed_blockers(candidate) else source
    _apply_review_repair(target, source, before_repair=before)
    target["repairFrom"] = before["version"]
    issues = target["repairIssues"]
    if len(issues) == 1 and (box := issues[0].get("repairBox")):
        previous = _generation(before).get("repairRegion")
        repeated = previous and all(
            max(box[axis], previous["box"][axis]) < min(box[axis + 2], previous["box"][axis + 2]) for axis in (0, 1)
        )
        if repeated:
            panel = issues[0].get("panel", 0)
            if previous["wholePanel"] or not 0 < panel <= len(target["payload"].get("panels", [])):
                box = None
            else:
                path = connection.scalar(select(assets.c.relative_path).where(assets.c.id == before["asset_id"]))
                box = enclosing_panel_box(storage.resolve_relative_path(path), box)
        if box is not None:
            target["redraw"] = {"box": box, "sourceId": target.pop("repairSource"), "wholePanel": bool(repeated),
                                "instruction": _repair_instruction(issues, include_evidence=True)}
        else:
            target["recomposePanel"] = True
    return target


def _review_repairs(connection, project_id, selected):
    versions = _project_page_versions(connection, project_id)
    counts: dict[int, int] = {}
    for row in versions:
        if "repairOf" in _generation(row):
            ordinal = row["page_ordinal"]
            counts[ordinal] = counts.get(ordinal, 0) + 1
    repairs = {row["page_ordinal"]: dict(row) for row in versions
               if row["is_active"] and (selected is None or row["page_ordinal"] in selected)
               and _reviewed_blockers(row) and counts.get(row["page_ordinal"], 0) < MAX_REVIEW_REDRAWS}
    if not repairs or selected is not None and set(repairs) != set(selected):
        raise InsightConflict("没有可按审片意见重绘的页面，请检查最新审片意见和本页重绘次数")
    return repairs


def _apply_review_repair(target, source, *, before_repair=None):
    recipe = _drawing_recipe(target, source)
    if _review_result(source).get("basis") != _review_basis(recipe):
        raise InsightConflict(f"第 {target['ordinal']} 页的审片依据已变化，请重新审片")
    target.update(recipe)
    target.pop("sceneAnchorPageId", None)
    target.pop("lettering", None)
    if source["dialogue_layout_json"] is not None:
        target["lettering"] = lettering_lines(_load(source["dialogue_layout_json"]))
    generation = _generation(source)
    target["artworkReadingOrder"] = generation.get("readingOrder")
    if "dialogueText" in generation:
        target["artworkDialogue"] = generation["dialogueText"]
    target["repairOf"] = int(source["version"])
    before = before_repair or source
    target["repairSource"] = before["asset_id"]
    target["repairIssues"] = _reviewed_blockers(before)


def _repair_instruction(issues, *, include_evidence):
    lines = []
    for issue in issues:
        parts = []
        if location := issue.get("observedLocation"):
            parts.append(f"待修图位置：{location}")
        if "panel" in issue:
            parts.append(f"目标为分镜第 {issue['panel']} 格")
        if include_evidence:
            parts.append(f"当前画面的问题：{issue['message']}")
        parts.append(issue["fix"])
        lines.append("。".join(part.rstrip("。") for part in parts))
    return "\n".join(lines)


def _assert_no_review_job(connection, project_id, action):
    if connection.scalar(select(jobs.c.id).where(
        jobs.c.continuation_project_id == project_id,
        jobs.c.status.in_(NONTERMINAL_JOB_STATUSES),
        func.json_extract(jobs.c.target_display_json, "$.continuationAction").in_((action, "chapter")),
    ).limit(1)) is not None:
        raise InsightConflict("该续写任务正在运行，请在任务中心查看")


def _review_targets(connection, project_id, config, selected, version, *, compare_with=None, before_repair=None):
    versions = _project_page_versions(connection, project_id)
    active = {row["page_ordinal"]: row for row in versions if row["is_active"]}
    chosen = active if version is None else {row["page_ordinal"]: row for row in versions
                                             if row["page_ordinal"] in selected and row["version"] == version}
    ordinals = sorted(chosen) if selected is None else selected
    if not ordinals or set(ordinals) - set(chosen):
        raise InsightConflict("请先生成需要审片的画面")
    targets = _image_targets(
        connection, project_id, config, ordinals, composition_guide=False,
        lettering_by_page={ordinal: chosen[ordinal]["dialogue_layout_json"] is not None for ordinal in ordinals},
    )
    for target in targets:
        ordinal = target["ordinal"]
        row = chosen[ordinal]
        recipe = _drawing_recipe(target, row)
        photos = [(row["asset_id"], f"待检查画面，第 {ordinal} 页")]
        references = {}
        if compare_with is not None:
            before = before_repair or compare_with
            photos.append((before["asset_id"], "重绘前的画面，用于核实旧问题是否修好"))
            references[compare_with["asset_id"]] = "当前采用的原画，用于核对人物、服装和构图是否保持"
            target["comparisonSource"] = {"id": compare_with["id"], "issues": _reviewed_blockers(before)}
        for adjacent in (ordinal - 1, ordinal + 1):
            if adjacent in active:
                references.setdefault(active[adjacent]["asset_id"], f"相邻的已采用画面，第 {adjacent} 页")
        for index, asset_id in enumerate(recipe["referenceAssetIds"], 1):
            purpose = "本页构图草图，用于核对分格、人物站位及气泡读序" if asset_id == recipe.get("guideAssetId") else f"分镜提示词的第 {index} 张参考图"
            references.setdefault(asset_id, purpose)
        compared_ids = {asset_id for asset_id, _ in photos}
        photos.extend((asset_id, purpose) for asset_id, purpose in references.items() if asset_id not in compared_ids)
        target.update(
            reviewVersionId=row["id"], reviewVersion=row["version"],
            reviewInputs={f"continuation_review_{ordinal:06d}_{index:03d}": asset_id
                          for index, (asset_id, _) in enumerate(photos, 1)},
            reviewRoles=[purpose for _, purpose in photos], reviewRecipe=recipe,
            reviewEditable=row["dialogue_layout_json"] is not None,
        )
    return targets


def _target_image_inputs(target: Mapping[str, Any]) -> dict[str, str]:
    inputs = _image_reference_roles(target["ordinal"], target["referenceAssetIds"])
    if "redraw" in target:
        inputs[f"continuation_redraw_{target['ordinal']:06d}"] = target["redraw"]["sourceId"]
    if "repairSource" in target:
        inputs[f"continuation_repair_{target['ordinal']:06d}"] = target["repairSource"]
    return inputs


def _image_reference_roles(ordinal: int, asset_ids: Sequence[str]) -> dict[str, str]:
    return {
        f"continuation_reference_{ordinal:06d}_{index:03d}": asset_id
        for index, asset_id in enumerate(asset_ids, start=1)
    }


def _continuation_job_target(
    config: Mapping[str, Any],
    step: Mapping[str, Any],
) -> dict[str, Any]:
    targets = config.get("targets")
    item_ordinal = step.get("itemOrdinal")
    if (
        not isinstance(targets, list)
        or not targets
        or isinstance(item_ordinal, bool)
        or not isinstance(item_ordinal, int)
        or not 1 <= item_ordinal <= len(targets)
    ):
        raise JobConflict("continuation job target snapshot is invalid")
    target = targets[item_ordinal - 1]
    if not isinstance(target, Mapping):
        raise JobConflict("continuation job target snapshot is invalid")
    return dict(target)


def _required_mapping_json(value: object, label: str) -> dict[str, Any]:
    if not isinstance(value, str):
        raise ValueError(f"{label} payload must be JSON text")
    loaded = json.loads(value)
    if not isinstance(loaded, Mapping):
        raise ValueError(f"{label} payload must be a JSON object")
    return dict(loaded)


def _positive_integer(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _is_sha256(value: object) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def _validated_analysis_inputs(value: object) -> list[dict[str, Any]]:
    required = {
        "resultId",
        "pageId",
        "pageNumber",
        "currentSourceChecksum",
    }
    if not isinstance(value, list) or not value:
        raise ValueError("analysisInputs must be a non-empty array")
    normalized: list[dict[str, Any]] = []
    for item in value:
        if not isinstance(item, Mapping) or set(item) != required:
            raise ValueError("analysisInputs contains an invalid item")
        result_id = item["resultId"]
        page_id = item["pageId"]
        checksum = item["currentSourceChecksum"]
        if any(
            not isinstance(field, str) or not field
            for field in (result_id, page_id)
        ) or (
            not isinstance(checksum, str)
            or len(checksum) != 64
            or any(
                character not in "0123456789abcdef"
                for character in checksum
            )
        ):
            raise ValueError("analysisInputs contains an invalid item")
        normalized.append(
            {
                "resultId": result_id,
                "pageId": page_id,
                "pageNumber": _positive_integer(
                    item["pageNumber"],
                    "analysisInputs.pageNumber",
                ),
                "currentSourceChecksum": checksum,
            }
        )
    if any(
        len({item[field] for item in normalized}) != len(normalized)
        for field in ("resultId", "pageId", "pageNumber")
    ):
        raise ValueError("analysisInputs contains duplicate identities")
    return normalized


def _validated_project_config(config: Mapping[str, Any]) -> dict[str, Any]:
    required = {"pageCount", "styleReferencePages", "direction"}
    optional = {"sourcePage", "editableDialogue"}
    if not required <= set(config) or set(config) - required - optional:
        raise ValueError(
            "continuation config requires exactly pageCount, "
            "styleReferencePages, and direction"
        )
    direction = config["direction"]
    if not isinstance(direction, str):
        raise ValueError("direction must be a string")
    source_page = config.get("sourcePage")
    editable_dialogue = config.get("editableDialogue", False)
    if not isinstance(editable_dialogue, bool):
        raise ValueError("editableDialogue must be a boolean")
    return {
        "pageCount": _positive_integer(config["pageCount"], "pageCount"),
        "styleReferencePages": _positive_integer(
            config["styleReferencePages"],
            "styleReferencePages",
        ),
        "direction": direction,
        **({"sourcePage": _positive_integer(source_page, "sourcePage")} if source_page is not None else {}),
        **({"editableDialogue": editable_dialogue} if "editableDialogue" in config else {}),
    }


def _public_project_config(payload: Mapping[str, Any]) -> dict[str, Any]:
    return _validated_project_config(
        {
            key: payload[key]
            for key in ("pageCount", "styleReferencePages", "direction", "sourcePage", "editableDialogue")
            if key in payload
        }
    )


def _validated_script_alternatives(value: object) -> list[dict[str, str]]:
    if not isinstance(value, list):
        raise ValueError("scriptAlternatives must be an array")
    names: set[str] = set()
    alternatives = []
    for entry in value:
        if not isinstance(entry, Mapping) or set(entry) != {"name", "content"}:
            raise ValueError("备选脚本需要名称和正文")
        name, content = entry["name"], entry["content"]
        if not isinstance(name, str) or not name.strip() or not isinstance(content, str) or not content.strip():
            raise ValueError("备选脚本需要名称和正文")
        name = name.strip()
        if name in names:
            raise ValueError("备选脚本的名称需唯一")
        names.add(name)
        alternatives.append({"name": name, "content": content})
    return alternatives


def _selected_ordinals(
    ordinals: Sequence[int] | None,
) -> list[int] | None:
    if ordinals is None:
        return None
    values = list(ordinals)
    if (
        not values
        or any(
            isinstance(value, bool) or not isinstance(value, int)
            for value in values
        )
        or any(value < 1 for value in values)
        or len(set(values)) != len(values)
    ):
        raise ValueError(
            "ordinals must be a non-empty sequence of unique positive integers"
        )
    return sorted(values)


def _empty_page_payload() -> dict[str, Any]:
    return {
        "storyText": "",
        "continuityText": "",
        "dialogueText": "",
        "characters": [],
        "finalPrompt": "",
        "status": "pending",
    }


def _validated_page_payload(payload: Mapping[str, Any], *, arrange_dialogue: bool = False) -> dict[str, Any]:
    required = {
        "storyText",
        "continuityText",
        "dialogueText",
        "characters",
        "finalPrompt",
        "status",
    }
    optional = {"staleReason", "characterFormIds", "drawingNotes", "scene", "outfitChanges",
                "lettering", "panels", "readingOrder"}
    unknown = set(payload) - required - optional
    missing = required - set(payload)
    if unknown or missing:
        raise ValueError("continuation page payload has invalid fields")
    text_fields = (
        "storyText",
        "continuityText",
        "dialogueText",
        "finalPrompt",
    )
    if any(not isinstance(payload[key], str) for key in text_fields):
        raise ValueError("continuation page payload has invalid text fields")
    if "drawingNotes" in payload and not isinstance(payload["drawingNotes"], str):
        raise ValueError("drawingNotes must be a string")
    scene = payload.get("scene", "")
    outfits = payload.get("outfitChanges", {})
    if not isinstance(scene, str) or not isinstance(outfits, Mapping) or any(
        not isinstance(name, str) or not name.strip() or not isinstance(outfit, str) or not outfit.strip()
        for name, outfit in outfits.items()
    ):
        raise ValueError("场景及换装说明格式无效")
    forms = payload.get("characterFormIds", {})
    if not isinstance(forms, Mapping) or any(
        not isinstance(character_id, str) or not character_id
        or not isinstance(form_id, str) or not form_id
        for character_id, form_id in forms.items()
    ):
        raise ValueError("characterFormIds must map character IDs to form IDs")
    characters = payload["characters"]
    if not isinstance(characters, list) or any(
        not isinstance(value, str) for value in characters
    ):
        raise ValueError("continuation page payload has invalid characters")
    status = payload["status"]
    if not isinstance(status, str) or status not in {
        "pending",
        "generating",
        "ready",
        "stale",
        "failed",
    }:
        raise ValueError("continuation page payload has invalid status")
    stale_reason = payload.get("staleReason")
    if stale_reason is not None and (
        not isinstance(stale_reason, str) or not stale_reason
    ):
        raise ValueError("continuation page payload has invalid staleReason")
    result = {
        **{key: payload[key] for key in text_fields},
        "characters": list(characters),
        "status": status,
        **({"drawingNotes": payload["drawingNotes"]} if "drawingNotes" in payload else {}),
        **({"characterFormIds": dict(forms)} if forms else {}),
        **({"staleReason": stale_reason} if stale_reason is not None else {}),
        **({"scene": scene.strip()} if scene.strip() else {}),
        **({"outfitChanges": dict(outfits)} if outfits else {}),
    }
    if "panels" in payload:
        order = payload.get("readingOrder", "rtl")
        if order not in ("rtl", "ltr"):
            raise ValueError("画格阅读顺序无效")
        panels = page_panels(payload["panels"], reading_order=order, arrange_dialogue=arrange_dialogue)
        lines = [line for panel in panels for line in panel["dialogue"]]
        result.update(panels=panels, readingOrder=order, dialogueText=dialogue_text(lines))
        if all("box" in line for line in lines):
            result["lettering"] = lettering_lines(lines)
    elif "lettering" in payload:
        result["lettering"] = lettering_lines(payload["lettering"])
    return result


def _storyboard_payload(result: object, *, generated: bool) -> dict[str, Any]:
    if not isinstance(result, Mapping) or not result.get("panels"):
        raise ValueError("continuation page response requires ordered panels")
    fields = ("storyText", "continuityText", "characters", "scene", "outfitChanges", "readingOrder", "panels")
    if not generated:
        fields += ("characterFormIds",)
        if unknown := result.keys() - {*fields, "ordinal"}:
            raise ValueError(f"创建分镜不支持字段：{', '.join(sorted(unknown))}")
    payload = _validated_page_payload({
        "dialogueText": "", "finalPrompt": "", "status": "ready",
        **{key: result[key] for key in fields if key in result},
    }, arrange_dialogue=generated)
    if not payload["storyText"].strip() or "lettering" not in payload:
        raise ValueError("continuation page response requires storyText and a box for each dialogue line")
    return payload


def _snapshot_inputs(snapshot: AnalysisInputSnapshot) -> list[dict[str, Any]]:
    return [
        {
            "resultId": page["resultId"],
            "pageId": page["pageId"],
            "pageNumber": page["pageNumber"],
            "currentSourceChecksum": page["currentSourceChecksum"],
        }
        for page in snapshot.pages
    ]


def _page_dto(
    row: Mapping[str, Any],
    payload: dict[str, Any],
    *,
    cast: Sequence[tuple[str, dict[str, Any]]],
    image_versions: Sequence[Mapping[str, Any]] = (),
    lettering_pending: bool = False,
) -> dict[str, Any]:
    if "panels" in payload:
        payload["panels"] = composition_panels(
            payload["panels"], reading_order=payload["readingOrder"], characters=payload["characters"],
        )
    version_recipes = [(version, _generation(version)) for version in image_versions]
    remaining = MAX_REVIEW_REDRAWS - sum("repairOf" in recipe for _, recipe in version_recipes)
    return {
        "continuationPageId": str(row["id"]),
        "ordinal": int(row["ordinal"]),
        "revision": int(row["revision"]),
        "payload": payload,
        "castReferences": [role for _, role in cast],
        "reviewRedrawsRemaining": max(0, remaining),
        **({"letteringPending": True} if lettering_pending and any(
            version["is_active"] and version["dialogue_layout_json"] is not None for version in image_versions
        ) else {}),
        "imageVersions": [
            {
                "version": int(version["version"]),
                "assetId": str(version["asset_id"]),
                "assetUrl": f"/api/v2/assets/{version['asset_id']}",
                "thumbnailUrl": (
                    f"/api/v2/assets/{version['thumbnail_asset_id']}"
                ),
                "active": bool(version["is_active"]),
                **{key: recipe[key] for key in ("artDirection", "referenceAssetIds") if key in recipe},
                **({"guideUrl": f"/api/v2/assets/{guide_id}"} if (guide_id := recipe.get("guideAssetId")) else {}),
                **({"automaticRepair": True} if "autoRepairRevision" in recipe else {}),
                **({"editableDialogue": True} if version["dialogue_layout_json"] is not None else {}),
                **({"review": _public_review(version)} if version["review_json"] else {}),
            }
            for version, recipe in version_recipes
        ],
    }


def _character_reference_catalog(
    connection: Connection, project_id: str,
) -> tuple[dict[str, Mapping[str, Any]], dict[str, list[dict[str, Any]]]]:
    characters = {
        row["name"]: row
        for row in connection.execute(
            select(continuation_characters)
            .where(continuation_characters.c.project_id == project_id)
            .order_by(continuation_characters.c.name)
        ).mappings()
    }
    reference = func.coalesce(
        continuation_character_forms.c.adopted_asset_id,
        continuation_character_forms.c.reference_asset_id,
    )
    rows = connection.execute(
        select(
            continuation_characters.c.name.label("character_name"),
            continuation_character_forms.c.id,
            continuation_character_forms.c.name,
            continuation_character_forms.c.payload_json,
            reference.label("asset_id"),
        )
        .join(
            continuation_characters,
            continuation_characters.c.id == continuation_character_forms.c.character_id,
        )
        .where(
            continuation_characters.c.project_id == project_id,
            continuation_characters.c.enabled.is_(True),
            reference.is_not(None),
        )
        .order_by(
            continuation_character_forms.c.adopted_asset_id.is_not(None).desc(),
            continuation_character_forms.c.created_at,
            continuation_character_forms.c.id,
        )
    ).mappings()
    forms: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        payload = _mapping(_load(row["payload_json"]))
        if payload.get("enabled") is not False:
            forms.setdefault(row["character_name"].casefold(), []).append({
                "formId": row["id"],
                "name": row["name"],
                "assetId": row["asset_id"],
                "assetUrl": f"/api/v2/assets/{row['asset_id']}",
                **({"sceneStart": payload["sceneStart"]} if type(payload.get("sceneStart")) is int else {}),
                **({"sceneOutfit": payload["sceneOutfit"]} if isinstance(payload.get("sceneOutfit"), str) else {}),
                **({"sourcePage": payload["sourcePage"]} if type(payload.get("sourcePage")) is int else {}),
                **({"preferred": True} if payload.get("preferred") is True else {}),
            })
    return characters, forms


def _page_cast(
    payload: Mapping[str, Any],
    characters: Mapping[str, Mapping[str, Any]],
    forms: Mapping[str, Sequence[dict[str, Any]]],
    names: Mapping[str, str],
    scene_start: int,
) -> list[tuple[str, dict[str, Any]]]:
    """Keep the storyboard name next to the resolved profile used to select a reference."""
    outfits = _outfit_changes(payload, names)
    selected = payload.get("characterFormIds", {})
    roles = {}
    for requested in payload["characters"]:
        canonical = names.get(requested.casefold())
        character_id = characters[canonical]["id"] if canonical else None
        name = canonical or requested
        choices = list(forms.get(name.casefold(), ())) if canonical else []
        eligible = [form for form in choices
                    if "sceneStart" not in form or form["sceneStart"] <= scene_start]
        default = max(eligible, key=lambda form: (form.get("sceneStart", 0), form.get("preferred", False)), default=None)
        active = next(
            (form for form in choices if form["formId"] == selected.get(character_id)),
            default,
        )
        needs_outfit = name in outfits and not any(
            form.get("sceneStart") == scene_start and form.get("sceneOutfit") == outfits[name] for form in choices
        )
        roles.setdefault(character_id or requested.casefold(), (requested, {
            "characterId": character_id,
            "name": name,
            "activeFormId": active["formId"] if active else None,
            **({"needsReference": True} if character_id and (not active or needs_outfit) else {}),
            "forms": [
                {key: value for key, value in form.items()
                 if key not in ("preferred", "sceneStart", "sceneOutfit", "sourcePage")}
                for form in choices
            ],
        }))
    return list(roles.values())


def _inherit_character_forms(connection, previous_id, new_id, adopted_pages, now) -> None:
    chosen = {
        role["characterId"]: role["activeFormId"]
        for page in adopted_pages for role in page["castReferences"]
        if role["characterId"] and role["activeFormId"]
    }
    people = connection.execute(
        select(continuation_characters).where(continuation_characters.c.project_id == previous_id)
    ).mappings().all()
    for person in people:
        person_id = str(uuid.uuid4())
        connection.execute(insert(continuation_characters).values(
            id=person_id, project_id=new_id, name=person["name"], aliases_json=person["aliases_json"],
            enabled=person["enabled"], payload_json=person["payload_json"], created_at=now, updated_at=now,
        ))
        versions = continuation_form_image_versions
        forms = connection.execute(select(continuation_character_forms, versions.c.thumbnail_asset_id).outerjoin(
            versions, (versions.c.form_id == continuation_character_forms.c.id) & versions.c.is_adopted.is_(True),
        ).where(
            continuation_character_forms.c.character_id == person["id"],
        ).order_by(continuation_character_forms.c.created_at, continuation_character_forms.c.id)).mappings().all()
        for form in forms:
            payload = _mapping(_load(form["payload_json"]))
            payload.pop("sceneStart", None)
            if person["id"] in chosen:
                payload["preferred"] = chosen[person["id"]] == form["id"]
            form_id = str(uuid.uuid4())
            connection.execute(insert(continuation_character_forms).values(
                id=form_id, character_id=person_id, name=form["name"],
                reference_asset_id=form["reference_asset_id"], reference_thumbnail_asset_id=form["reference_thumbnail_asset_id"],
                adopted_asset_id=form["adopted_asset_id"], payload_json=_json(payload), created_at=now, updated_at=now,
            ))
            # Carry one reversible choice, not the previous episode's candidate history.
            if form["adopted_asset_id"]:
                _insert_form_image_version(
                    connection, form_id, form["adopted_asset_id"],
                    form["thumbnail_asset_id"] or form["adopted_asset_id"], adopted=True,
                )


def _character_dto(row: Mapping[str, Any]) -> dict[str, Any]:
    try:
        aliases = _load(row["aliases_json"])
        if not isinstance(aliases, list) or any(
            not isinstance(value, str) for value in aliases
        ):
            raise ValueError("continuation character aliases are invalid")
        payload = _required_mapping_json(
            row["payload_json"],
            "continuation character",
        )
    except (json.JSONDecodeError, TypeError, ValueError) as exc:
        raise InsightConflict(
            "continuation character data is invalid; clear the project"
        ) from exc
    return {
        "characterId": str(row["id"]),
        "projectId": str(row["project_id"]),
        "name": str(row["name"]),
        "aliases": aliases,
        "enabled": bool(row["enabled"]),
        "payload": payload,
        "revision": int(row["revision"]),
    }


def _normalize_character_identity(
    name: str,
    aliases: Sequence[str],
) -> tuple[str, list[str]]:
    normalized_name = name.strip()
    if not normalized_name or len(normalized_name) > 500:
        raise ValueError("character name must contain 1-500 characters")
    if any(not isinstance(value, str) for value in aliases):
        raise ValueError("character aliases must be strings")
    normalized_aliases = [value.strip() for value in aliases]
    if any(not value for value in normalized_aliases):
        raise ValueError("character aliases must not be blank")
    if len(set(normalized_aliases)) != len(normalized_aliases):
        raise ValueError("character aliases must be unique")
    return normalized_name, normalized_aliases


def _form_name(value: str) -> str:
    result = value.strip()
    if not result or len(result) > 500:
        raise ValueError("form name must contain 1-500 characters")
    return result


def _image_info(payload: bytes) -> dict[str, Any]:
    from PIL import Image

    with Image.open(BytesIO(payload)) as image:
        image.verify()
    with Image.open(BytesIO(payload)) as image:
        image_format = str(image.format or "PNG").upper()
        width, height = image.size
    media_type = {
        "JPEG": ("jpg", "image/jpeg"),
        "WEBP": ("webp", "image/webp"),
        "PNG": ("png", "image/png"),
    }.get(image_format)
    if media_type is None:
        raise ValueError(
            f"image provider returned unsupported {image_format} data"
        )
    extension, mime_type = media_type
    return {
        "extension": extension,
        "mimeType": mime_type,
        "width": width,
        "height": height,
    }


def _thumbnail_image(payload: bytes) -> dict[str, Any]:
    from PIL import Image, ImageOps

    with Image.open(BytesIO(payload)) as source:
        oriented = ImageOps.exif_transpose(source)
        oriented.load()
        thumbnail = oriented.copy()
        thumbnail.thumbnail((320, 320), Image.Resampling.LANCZOS)
        if thumbnail.mode not in {"RGB", "RGBA"}:
            thumbnail = thumbnail.convert("RGBA")
        output = BytesIO()
        thumbnail.save(output, format="WEBP", quality=80, method=4)
        width, height = thumbnail.size
        thumbnail.close()
        if oriented is not source:
            oriented.close()
    return {
        "bytes": output.getvalue(),
        "width": width,
        "height": height,
    }
