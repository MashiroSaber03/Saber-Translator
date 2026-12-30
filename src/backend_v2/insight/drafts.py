"""Author-supplied analysis uses the same staging runs and published heads as model jobs."""

import hashlib
import json
import uuid

from sqlalchemy import delete, select, update

from src.backend_v2.auth.ownership import effective_owner_id
from src.backend_v2.insight import book_context
from src.backend_v2.insight.commands import InsightAnalysisCommandService, normalize_analysis_command
from src.backend_v2.insight.derived import (
    InsightDerivedRepository, _canonical_timeline_references, _normalized_timeline_result, _validate_timeline_parts,
)
from src.backend_v2.insight.page_schema import normalize_page_analysis
from src.backend_v2.insight.repository import (
    InsightConflict, InsightLocked, InsightRepository,
    _idempotency_replay, _record_idempotency, mark_book_insight_derived_stale, open_analysis_draft,
)
from src.backend_v2.serialization import canonical_json
from src.backend_v2.storage.database import immediate_transaction, read_transaction
from src.backend_v2.storage.schema import (
    NONTERMINAL_JOB_STATUSES, analysis_artifacts, analysis_heads, analysis_page_results,
    analysis_run_targets, analysis_runs, jobs, timeline_versions, vector_generations,
)
from src.backend_v2.timestamps import utcnow


def _numbers(values, total):
    if not isinstance(values, list) or not values or any(type(n) is not int or not 1 <= n <= total for n in values):
        raise ValueError(f"原稿页码必须在 1 到 {total} 之间")
    if len(set(values)) != len(values):
        raise ValueError("原稿页码重复")
    return values


def _read_numbers(selection, total):
    numbers = []
    for token in selection.split(","):
        start, sep, end = token.partition("-")
        first = int(start)
        last = int(end) if sep else first
        if not 1 <= first <= last <= total or len(numbers) + last - first + 1 > total:
            raise ValueError(f"请给出 1 到 {total} 内不重复的页码或范围")
        numbers.extend(range(first, last + 1))
    return _numbers(numbers, total)


def _source(connection, book_id):
    _, originals = InsightAnalysisCommandService._resolve_targets_in_connection(
        connection, book_id=book_id, scope="full", chapter_ids=(), page_ids=(),
    )
    heads = connection.execute(select(
        analysis_heads.c.page_id, analysis_heads.c.active_run_id, analysis_heads.c.active_result_id,
        analysis_page_results.c.page_number_snapshot, analysis_page_results.c.source_checksum,
    ).outerjoin(analysis_page_results, analysis_heads.c.active_result_id == analysis_page_results.c.id)
        .where(analysis_heads.c.book_id == book_id))
    live = {row.page_id: row for row in heads}
    # Page heads can change before a background run switches the whole book.
    stamp = [(p.chapter_id, p.page_id, p.source_asset_id, p.source_checksum,
              live[p.page_id].active_result_id if p.page_id in live else None) for p in originals]
    # A web rebuild can replace an overview or timeline without switching any page head.
    # Derived search indexes and the automatically assembled context are not author edits.
    versions = {head.active_run_id for head in live.values()}
    versions.update(connection.scalars(select(analysis_artifacts.c.id).where(
        analysis_artifacts.c.book_id == book_id, analysis_artifacts.c.kind == "overview",
        analysis_artifacts.c.is_active.is_(True),
    )))
    versions.update(connection.scalars(select(timeline_versions.c.id).where(
        timeline_versions.c.book_id == book_id, timeline_versions.c.is_active.is_(True),
    )))
    return originals, live, {
        "source": hashlib.sha256(canonical_json(stamp).encode()).hexdigest(),
        "baseVersions": sorted(versions),
    }


def _outdated(config, current):
    return config["source"] != current["source"] or config.get("baseVersions", []) != current["baseVersions"]


def _draft(connection, book_id):
    return connection.execute(select(analysis_runs).where(
        analysis_runs.c.book_id == book_id, analysis_runs.c.owner_user_id == effective_owner_id(),
        open_analysis_draft(),
    )).mappings().one_or_none()


def _progress(run, config):
    return {
        "runId": run["id"], "scope": run["scope"], "revision": config["draftRevision"],
        "targetCount": run["target_count"], "savedCount": run["success_count"],
        "reusedCount": run["target_count"] - len(config["selected"]),
    }


class AnalysisDrafts:
    def __init__(self, engine):
        self.engine = engine
        self.commands = InsightAnalysisCommandService(engine)
        self.derived = InsightDerivedRepository(engine)

    def status(self, book_id, selection):
        with read_transaction(self.engine) as conn:
            originals, live, current = _source(conn, book_id)
            draft = _draft(conn, book_id)
            state = {"bookId": book_id, "pageCount": len(originals)}
            if None in live:
                state["activeRunId"] = live[None].active_run_id
            # Removing the last page can invalidate summaries without moving or missing any surviving page.
            state["contextStatus"] = conn.scalar(select(analysis_artifacts.c.status).where(
                analysis_artifacts.c.book_id == book_id, analysis_artifacts.c.kind == "compressed_context",
                analysis_artifacts.c.is_active.is_(True),
            )) or "missing"
            for field, table in (("timelineStatus", timeline_versions), ("vectorStatus", vector_generations)):
                state[field] = conn.scalar(select(table.c.status).where(
                    table.c.book_id == book_id, table.c.is_active.is_(True),
                )) or "missing"
            state["missingPages"] = [p.page_number for p in originals if p.page_id not in live
                                     or live[p.page_id].source_checksum != p.source_checksum]
            state["movedPages"] = [p.page_number for p in originals if p.page_id in live
                                   and live[p.page_id].page_number_snapshot != p.page_number]
            if draft:
                config = json.loads(draft["config_json"])
                state["draft"] = {
                    **_progress(draft, config),
                    "outdated": _outdated(config, current),
                    "pendingPages": list(conn.scalars(select(analysis_run_targets.c.page_number_snapshot).where(
                        analysis_run_targets.c.run_id == draft["id"], analysis_run_targets.c.status == "pending",
                    ).order_by(analysis_run_targets.c.ordinal))),
                }
            if selection:
                selected = [originals[n - 1] for n in _read_numbers(selection, len(originals))]
                result = analysis_page_results.c
                query = select(result.page_id, result.source_checksum, result.payload_json).where(
                    result.page_id.in_([p.page_id for p in selected]))
                if draft:
                    if state["draft"]["outdated"]:
                        raise InsightConflict("原稿或正式分析已变化，请先核对草稿和当前原稿")
                    query = query.where(result.run_id == draft["id"])
                else:
                    query = query.join(analysis_heads, analysis_heads.c.active_result_id == result.id)
                saved = {(key, checksum): raw for key, checksum, raw in conn.execute(query)}
                state["pages"] = []
                for p in selected:
                    item = {"pageNumber": p.page_number, "pageId": p.page_id, "assetId": p.source_asset_id,
                            "chapterId": p.chapter_id}
                    raw = saved.get((p.page_id, p.source_checksum))
                    if raw:
                        item["analysis"] = json.loads(raw)
                    state["pages"].append(item)
            return state

    def write(self, book_id, action, body, key):
        scope = f"analysis-draft:{action}:{book_id}"
        now = utcnow()
        with immediate_transaction(self.engine) as conn:
            InsightRepository._assert_book(conn, book_id)
            request_hash, replay = _idempotency_replay(conn, scope=scope, key=key, payload=body, now=now)
            if replay is not None:
                return replay
            draft = _draft(conn, book_id)
            if action == "discard":
                self._check_revision(draft, body)
                conn.execute(delete(analysis_runs).where(analysis_runs.c.id == draft["id"]))
                response = {"discarded": draft["id"]}
            else:
                if conn.scalar(select(jobs.c.id).where(
                    jobs.c.book_id == book_id, jobs.c.kind.in_(("insight_analysis", "derived_rebuild", "vector_rebuild")),
                    jobs.c.status.in_(NONTERMINAL_JOB_STATUSES),
                ).limit(1)):
                    raise InsightLocked("本书正在分析或重建资料，请等任务结束后再核对")
                originals, _, current = _source(conn, book_id)
                if action in ("begin", "recover"):
                    if action == "begin" and draft:
                        raise InsightConflict("已有未发布的分析，请先查看进度并接手")
                    if action == "recover":
                        config = self._check_revision(draft, body)
                        if not _outdated(config, current):
                            raise InsightConflict("草稿与原稿一致，可直接接着分析")
                        if not set(current["baseVersions"]).issubset(config.get("baseVersions", [])):
                            raise InsightConflict("正式分析已更新，不能自动合并，请保留旧稿并核对新版本")
                        body = self._recover_scope(conn, draft, config)
                    response = self._begin(conn, book_id, body, originals, current, draft)
                else:
                    config = self._check_revision(draft, body)
                    if _outdated(config, current):
                        raise InsightConflict("原稿、页序或正式分析已变化，不能覆盖当前版本")
                    if action == "save":
                        response = self._save(conn, draft, config, originals, body.get("pages"))
                    elif action == "publish":
                        response = self._publish(conn, draft, config, len(originals), body)
                    else:
                        raise ValueError("unknown draft operation")
            _record_idempotency(conn, scope=scope, key=key, request_hash=request_hash, response=response,
                                http_status=200, resource_type="analysis_run", resource_id=response.get("runId"), now=now)
            return response

    @staticmethod
    def _check_revision(draft, body):
        if not draft or draft["id"] != body.get("runId"):
            raise InsightConflict("分析草稿已切换或已发布，请重新查看进度")
        config = json.loads(draft["config_json"])
        revision = body.get("baseRevision")
        if type(revision) is not int or revision != config["draftRevision"]:
            raise InsightConflict("草稿版本已更新，请读取新稿后再合并修改")
        return config

    @staticmethod
    def _recover_scope(conn, draft, config):
        scope = draft["scope"]
        if scope in ("full", "incremental"):
            return {"scope": scope}
        targets = analysis_run_targets.c
        field = targets.page_id if scope == "page" else targets.chapter_id
        ids = list(conn.scalars(select(field).distinct().where(
            targets.run_id == draft["id"], targets.page_number_snapshot.in_(config["selected"]),
            field.is_not(None),
        )))
        if not ids:
            raise InsightConflict("原选范围已删除，不能自动改选其他页")
        return {"scope": scope, "pageIds" if scope == "page" else "chapterIds": ids}

    def _begin(self, conn, book_id, body, originals, current, draft):
        command = {"bookId": book_id, "scope": "incremental", **body}
        if "pageNumbers" in command:
            numbers = _numbers(command.pop("pageNumbers"), len(originals))
            command["pageIds"] = [originals[n - 1].page_id for n in numbers]
        request = normalize_analysis_command(command)
        scope = request["scope"]
        _, selected = self.commands._resolve_targets_in_connection(
            conn, book_id=book_id, scope=scope, chapter_ids=request["chapterIds"], page_ids=request["pageIds"],
        )
        targets, reused = self.commands._reuse_book_results(conn, book_id, selected, scope)
        run_id = str(uuid.uuid4())
        config = {**current, "draftRevision": 1, "selected": [p.page_number for p in selected],
                  "analysis": {"layers": []}}
        pending = config["selected"]
        if draft:
            prior = {row["page_id_snapshot"]: row for row in conn.execute(select(analysis_page_results).where(
                analysis_page_results.c.run_id == draft["id"],
            )).mappings()}
            pending = []
            for target in selected:
                copy = target.copy_result(prior.get(target.page_id))
                if copy is None:
                    pending.append(target.page_number)
                else:
                    reused.append(copy)
            # Retire the invalid edition in the same transaction, keeping its historical preview until GC.
            InsightRepository.close_unpublished_run(conn, run_id=draft["id"], cancelled=True)
        InsightRepository.insert_run(conn, run_id=run_id, job_id=None, book_id=book_id, scope=scope,
                                     config=config, targets=[p.mapping() for p in targets])
        InsightRepository.copy_page_successes(conn, run_id=run_id, scope=scope, copies=reused)
        return {**_progress(_draft(conn, book_id), config), "pendingPages": pending}

    @staticmethod
    def _save(conn, draft, config, originals, pages):
        if not isinstance(pages, list) or not pages or not all(isinstance(p, dict) for p in pages):
            raise ValueError("pages 应为非空的逐页分析列表")
        numbers = _numbers([p.get("page_number") for p in pages], len(originals))
        if not set(numbers).issubset(config["selected"]):
            raise InsightConflict("不能修改本次范围之外的页面，指定重分析时请选择对应页")
        copies = []
        for n, page in zip(numbers, pages):
            target = originals[n - 1].mapping()
            target.pop("chapter_id")
            raw = {"key_events": [], "continuity_notes": "", "warnings": [], **page}
            payload = normalize_page_analysis({"pages": [raw]}, **target)
            copies.append({**target, "payload": payload})
        # Only replace unpublished pages in this draft. Published results remain immutable.
        run_id = draft["id"]
        conn.execute(delete(analysis_page_results).where(
            analysis_page_results.c.run_id == run_id, analysis_page_results.c.page_number_snapshot.in_(numbers),
        ))
        InsightRepository.copy_page_successes(conn, run_id=run_id, scope=draft["scope"], copies=copies)
        config["draftRevision"] += 1
        conn.execute(update(analysis_runs).where(analysis_runs.c.id == run_id).values(config_json=canonical_json(config)))
        return _progress(_draft(conn, draft["book_id"]), config)

    def _publish(self, conn, draft, config, total, body):
        run_id = draft["id"]
        if draft["success_count"] != draft["target_count"]:
            raise InsightConflict("所选范围仍有未保存的页面，请先查询草稿进度")
        frozen = self.derived.snapshot_for_run(run_id=run_id, connection=conn)
        complete = len(frozen.pages) == total
        if not complete and body.keys() - {"runId", "baseRevision"}:
            raise ValueError("尚未覆盖全书，请仅发布已选页面，不要写入全书总结")
        if complete:
            self._summarize(conn, frozen, config, body)
        layers = self.derived._context_layers(conn, run_id, frozen.pages)
        context = book_context.assemble(frozen.pages, layers, page_count=total)
        self.derived.publish_artifact(connection=conn, frozen=frozen, kind="compressed_context",
                                      template="default", payload=context, activate=False)
        mark_book_insight_derived_stale(conn, book_id=draft["book_id"], now=utcnow())
        result = InsightRepository.finalize_run(conn, run_id=run_id)
        return {**result, "pageCount": total, "wholeBook": complete, "timeline": bool(body.get("events"))}

    def _summarize(self, conn, frozen, config, body):
        summary = body.get("story_summary")
        if not isinstance(summary, str) or not summary.strip():
            raise ValueError("全书发布需要 story_summary")
        if not isinstance(body.get("events"), list) or not isinstance(body.get("characters"), list):
            raise ValueError("请提供时间线 events 和人物 characters，无对应内容时传空数组")
        overviews = {"story_summary": ("剧情梗概", summary)}
        if "no_spoiler" in body:
            if not isinstance(body["no_spoiler"], str) or not body["no_spoiler"].strip():
                raise ValueError("无剧透简介不能为空")
            overviews["no_spoiler"] = ("无剧透简介", body["no_spoiler"])
        if body["events"]:
            timeline = _normalized_timeline_result({
                "content": {k: body[k] for k in ("story_summary", "plot_arcs", "plot_threads") if k in body},
                "events": body["events"], "characters": body["characters"],
            }, mode="enhanced", fallback_reason=None)
            characters = timeline["characters"]
            for arc in timeline["content"].get("plot_arcs", []):
                if arc["page_range"]["end"] > len(frozen.pages):
                    raise ValueError("篇章超出原稿范围")
            for thread in timeline["content"].get("plot_threads", []):
                if any(thread.get(k, 0) > len(frozen.pages) for k in ("introduced_at", "resolved_at")):
                    raise ValueError("剧情线超出原稿范围")
            self.derived.publish_timeline(connection=conn, frozen=frozen, result=timeline, activate=False)
        else:
            if body.get("plot_arcs") or body.get("plot_threads"):
                raise ValueError("剧情线需要有原页依据的时间线事件")
            _, _, characters = _validate_timeline_parts(
                content={}, events=[], characters=body["characters"], require_events=False,
            )
            _canonical_timeline_references(pages=frozen.pages, events=[], characters=characters)
        if characters:
            for character in characters:
                aliases = character.get("aliases", [])
                if not isinstance(aliases, list) or any(not isinstance(a, str) for a in aliases):
                    raise ValueError("人物别名 aliases 应为字符串数组")
            guide = "\n\n".join(f"{c['name']}（初见于第 {c['first_page']} 页）\n{c['description']}" for c in characters)
            overviews["character_guide"] = ("人物指南", guide)
        for template, (title, content) in overviews.items():
            self.derived.publish_artifact(connection=conn, frozen=frozen, kind="overview", template=template,
                                          payload={"title": title, "content": content}, activate=False)

        # The author chooses section boundaries independently of the upload batches.
        groups = body.get("sections", [])
        if not isinstance(groups, list):
            raise ValueError("sections 必须为数组")
        layers = config["analysis"]["layers"]
        count = len(frozen.pages)
        for name, sections in (("分段", groups), ("全书", [{"endPage": count, "summary": summary}])):
            if not sections:
                continue
            start = 0
            units = []
            for item in sections:
                if not isinstance(item, dict) or set(item) != {"endPage", "summary"}:
                    raise ValueError("每段需要 endPage 和 summary")
                end = item["endPage"]
                if type(end) is not int or not start < end <= count or not isinstance(item["summary"], str) or not item["summary"].strip():
                    raise ValueError("核对分段末页和摘要，页码需依次递增")
                pages = frozen.pages[start:end]
                chapters = {p["chapterId"] for p in pages}
                events = [e for p in pages for e in p["analysis"]["key_events"]] if not layers else []
                units.append({"unitIndex": len(units), "pages": list(pages),
                              "chapterId": next(iter(chapters)) if len(chapters) == 1 else None,
                              "content": {"summary": item["summary"], "key_events": events}})
                start = end
            if start != count:
                raise ValueError("末段需覆盖到全书最后一页")
            self.derived.publish_layer(conn, run_id=frozen.source_run_id, layer_index=len(layers),
                                       layer_name=name, units=units)
            layers.append({"index": len(layers), "name": name})
        conn.execute(update(analysis_runs).where(analysis_runs.c.id == frozen.source_run_id)
                     .values(config_json=canonical_json(config)))
