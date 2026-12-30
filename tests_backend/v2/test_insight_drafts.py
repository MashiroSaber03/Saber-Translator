"""Exercise the public analysis boundary and consumers with no AI configuration."""

from datetime import timedelta
from io import BytesIO

import pytest
from flask import Flask
from PIL import Image
from sqlalchemy import func, select

from src.backend_v2.content.image_import import ImageImportService
from src.backend_v2.content.repository import ContentRepository
from src.backend_v2.insight.commands import InsightAnalysisCommandService
from src.backend_v2.insight.continuation import ContinuationRepository
from src.backend_v2.insight.derived import InsightDerivedCommandService, InsightDerivedRepository
from src.backend_v2.insight.gc import InsightReachabilityGarbageCollector
from src.backend_v2.insight.qa import InsightQACommandService
from src.backend_v2.insight.repository import InsightRepository
from src.backend_v2.insight.routes import create_insight_blueprint
from src.backend_v2.settings.resolver import SettingsResolver
from src.backend_v2.storage.assets import AssetStorageService
from src.backend_v2.storage.schema import jobs
from tests_backend.v2.test_stage5_insight import (
    FakeDerivedAlgorithms, FakeInsightAlgorithms, FakeVectorStore, LOCAL_PROFILE,
    _import_insight_test_page, _run_derived_job, _run_job, insight_platform,
)


@pytest.fixture()
def drafts(insight_platform):
    engine = insight_platform["engine"]
    app = Flask("insight-drafts")
    app.register_blueprint(create_insight_blueprint(
        engine=engine, data_root=insight_platform["data_root"], profile=LOCAL_PROFILE,
    ))
    client = app.test_client()
    book = insight_platform["book"]["id"]
    url = f"/api/v2/insight/books/{book}/analysis-draft"

    def call(method="GET", data=None, key=None, status=200, query=""):
        post = method in ("publish", "recover")
        path = url + (f"/{method}" if post else "") + query
        result = client.open(path, method="POST" if post else method,
                             json=data, headers={"Idempotency-Key": key} if key else {})
        assert result.status_code == status, result.get_data(as_text=True)[:500]
        return result.get_json()

    return call


def version(info):
    return {"runId": info["runId"], "baseRevision": info["revision"]}


def batch(info, n, text):
    return {**version(info), "pages": [{"page_number": n, "page_summary": text}]}


def summaries(info):
    return {
        **version(info), "story_summary": "发现失物，物归原主。", "no_spoiler": "一件失物引出偶遇。",
        "sections": [{"endPage": 1, "summary": "捡到围巾"}, {"endPage": 2, "summary": "归还围巾"}],
        "events": [{"summary": "归还失物", "page_numbers": [2]}],
        "characters": [{"name": "甲", "aliases": ["小甲"], "description": "拾到围巾的人", "first_page": 1,
                        "key_moments": [{"summary": "归还围巾", "page": 2}], "related_page_numbers": [1, 2]}],
    }


def saved_pair(drafts):
    start = drafts("POST", {}, "pair")
    return drafts("PUT", {**version(start), "pages": [
        {"page_number": 1, "page_summary": "甲拾起围巾。",
         "key_events": [{"summary": "拾起围巾", "importance": "medium"}]},
        {"page_number": 2, "page_summary": "乙接回围巾。"},
    ]}, "pair-save")


def test_replacement_does_not_pair_old_text_with_new_image(drafts, insight_platform):
    drafts("publish", summaries(saved_pair(drafts)), "pub")
    replace_first_page(insight_platform)
    read = drafts(query="?pages=1,2")
    assert read["missingPages"] == [1] and "analysis" not in read["pages"][0]
    assert read["pages"][1]["analysis"]["page_summary"] == "乙接回围巾。"
    assert drafts("POST", {}, "changed")["pendingPages"] == [1]


def test_resume_ranges_use_book_page_numbers(drafts):
    assert [p["pageNumber"] for p in drafts(query="?pages=1-2")["pages"]] == [1, 2]
    assert [p["pageNumber"] for p in drafts(query="?pages=2,1")["pages"]] == [2, 1]
    for invalid in ("0", "1-9999999999", "2-1", "1,1", "1-", "oops"):
        drafts(query=f"?pages={invalid}", status=422)


def test_reordering_and_removing_tail_preserve_only_matching_pages(drafts, insight_platform):
    drafts("publish", summaries(saved_pair(drafts)), "pub")
    engine = insight_platform["engine"]
    content = ContentRepository(engine)
    chapter = content.list_chapters(insight_platform["book"]["id"])["chapters"][0]
    first, last = insight_platform["page_ids"]
    content.reorder_pages(chapter_id=chapter["id"], ordered_ids=[last, first],
                          base_revision=chapter["pageOrderRevision"])
    assert drafts()["movedPages"] == [1, 2]
    ordered = drafts("POST", {}, "reorder")
    assert ordered["reusedCount"] == 2 and not ordered["pendingPages"]
    read = drafts(query="?pages=1")["pages"][0]
    assert read["pageId"] == last and read["analysis"]["page_number_snapshot"] == 1
    updated = summaries(ordered)
    updated.pop("sections")
    drafts("publish", updated, "published-order")
    content.delete_page(first)
    status = drafts()
    assert not status["missingPages"] and not status["movedPages"]
    assert status["contextStatus"] == "stale" and status["timelineStatus"] == "stale"
    shortened = drafts("POST", {}, "short")
    assert shortened["reusedCount"] == 1 and not shortened["pendingPages"]
    drafts("publish", dict(version(shortened), story_summary="乙接回围巾。",
                           events=[{"summary": "接过", "page_numbers": [1]}], characters=[]), "renewed")
    assert drafts()["contextStatus"] == "ready"


def test_reuse_in_vector_rebuild_and_web_increment(drafts, insight_platform):
    engine, book = insight_platform["engine"], insight_platform["book"]["id"]
    drafts("publish", summaries(saved_pair(drafts)), "pub")
    continuation = ContinuationRepository(engine)
    project = continuation.sync_latest(book_id=book, idempotency_key="pin-original")
    original = continuation.story_source(project_id=project["projectId"])
    service = InsightDerivedCommandService(engine)
    service.create_job(book_id=book, kind="vector", template="default", idempotency_key="index")
    store = FakeVectorStore()
    assert _run_derived_job(insight_platform, algorithms=FakeDerivedAlgorithms(), vector_store=store) == "completed"
    assert any(r["document"] == "拾起围巾" for r in store.publications[0]["event_records"])
    assert InsightDerivedRepository(engine).qa_status(book_id=book)["available"]
    _import_insight_test_page(insight_platform, chapter_id=insight_platform["chapter"]["id"],
                              logical_path="tail.png", color=(12, 1, 6), idempotency_key="add")
    assert drafts()["missingPages"] == [3]
    InsightAnalysisCommandService(engine).create_analysis_job(
        command={"bookId": book, "scope": "incremental"}, idempotency_key="add-model",
    )
    fake = FakeInsightAlgorithms()
    assert _run_job(insight_platform, fake) == "completed"
    assert fake.calls == [3]
    assert drafts(query="?pages=1")["pages"][0]["analysis"]["page_summary"] == "甲拾起围巾。"
    # The newer edition must not become a source of implicit illustration references before sync.
    assert continuation.story_source(project_id=project["projectId"]) == original
    assert continuation.bootstrap(book_id=book)["project"] == project
    refreshed = continuation.sync_latest(book_id=book, expected_project_id=project["projectId"],
                                         base_revision=project["revision"], idempotency_key="sync-new")
    sources = continuation.story_source(project_id=project["projectId"])["pages"]
    assert len(sources) == 3 and refreshed["styleAssetIds"][0] == sources[-1]["assetId"]


def test_invalid_character_cannot_break_published_consumers(drafts):
    saved = saved_pair(drafts)
    summary = summaries(saved)
    summary["characters"][0]["aliases"] = "非数组"
    drafts("publish", summary, "bad-alias", 422)
    assert "activeRunId" not in drafts()
    assert drafts("publish", summaries(saved), "corrected")["wholeBook"]


def test_invalid_batch_and_references_leave_original_draft_intact(drafts, insight_platform):
    draft = saved_pair(drafts)
    drafts("PUT", {**version(draft), "pages": [
        {"page_number": 1, "page_summary": "不应写入"},
        {"page_number": 2, "page_summary": " "},
    ]}, "blank", 422)
    assert drafts(query="?pages=1")["pages"][0]["analysis"]["page_summary"] == "甲拾起围巾。"
    invalid = summaries(draft)
    invalid["characters"][0]["key_moments"][0]["page"] = 3
    drafts("publish", invalid, "unknown-page", 409)
    assert drafts()["draft"]["revision"] == draft["revision"]
    drafts("publish", summaries(draft), "good")
    refresh = drafts("POST", {"scope": "chapter", "chapterIds": [insight_platform["chapter"]["id"]]}, "chapter")
    assert refresh["pendingPages"] == [1, 2]
    assert drafts()["activeRunId"] == draft["runId"]
    drafts("DELETE", version(refresh), "discard-chapter")
    assert drafts()["activeRunId"] == draft["runId"]


@pytest.mark.parametrize("kind,template", [("timeline", "default"), ("overview", "story_summary")])
def test_web_summary_refresh_cannot_be_overwritten_by_an_open_draft(drafts, insight_platform, kind, template):
    book, engine = insight_platform["book"]["id"], insight_platform["engine"]
    drafts("publish", summaries(saved_pair(drafts)), "initial")
    update = drafts("POST", {}, "draft")
    InsightDerivedCommandService(engine).create_job(book_id=book, kind=kind, template=template, idempotency_key="web")
    drafts("publish", summaries(update), "locked", 423)
    assert _run_derived_job(insight_platform, algorithms=FakeDerivedAlgorithms(), vector_store=FakeVectorStore()) == "completed"
    drafts("publish", summaries(update), "stale", 409)
    assert drafts()["draft"]["outdated"]
    drafts("recover", version(update), "avoid-blind-merge", 409)


def test_portraits_can_keep_their_names_without_inventing_an_event(drafts, insight_platform):
    start = drafts("POST", {}, "start")
    saved = drafts("PUT", {**version(start), "pages": [
        {"page_number": 1, "page_summary": "封面。"},
        {"page_number": 2, "page_summary": "甲的肖像。"},
    ]}, "save")
    body = dict(version(saved), story_summary="肖像集。", events=[], characters=[
        {"name": "甲", "description": "图注中署名的模特", "first_page": 2, "key_moments": []},
    ])
    assert not drafts("publish", body, "portrait")["timeline"]
    guide = InsightDerivedRepository(insight_platform["engine"]).get_artifact(
        book_id=insight_platform["book"]["id"], kind="overview", template="character_guide",
    )
    assert "甲" in guide["payload"]["content"]


def test_illustrations_without_a_story_do_not_invent_a_timeline(drafts, insight_platform):
    start = drafts("POST", {"scope": "full"}, "start")
    saved = drafts("PUT", {**version(start), "pages": [
        {"page_number": 1, "page_summary": "扉页为无人街景。"},
        {"page_number": 2, "page_summary": "跨页花纹和署名。"},
    ]}, "art")
    done = drafts("publish", {**version(saved), "story_summary": "街景主题画集。",
                              "events": [], "characters": []}, "end")
    assert done["wholeBook"] and not done["timeline"]
    assert drafts()["timelineStatus"] == "missing"
    assert ContinuationRepository(insight_platform["engine"]).bootstrap(
        book_id=insight_platform["book"]["id"])["missing"] == ["timeline"]


def test_missing_models_are_explained_before_queuing_work(drafts, insight_platform):
    from src.backend_v2.storage.platform_repositories import BookSettingMutation, SettingsRepository

    engine, book = insight_platform["engine"], insight_platform["book"]["id"]
    settings = SettingsRepository(engine)
    app, = settings.load(domains=("insight",))["settings"]
    profile = {**app["payload"], **{k: {"provider": "online"} for k in ("vlm", "chat", "embedding", "reranker")}}
    settings.save_transaction(book_settings_edits=(BookSettingMutation(book, "insight", profile, 0),))
    drafts("publish", summaries(saved_pair(drafts)), "publish")
    service = InsightQACommandService(engine)
    for mode, question in (("global", "主旨"), ("exact", "第 1 页发生了什么？")):
        with pytest.raises(ValueError, match="语言模型"):
            service.create(book_id=book, command={"mode": mode, "question": question})
    with pytest.raises(ValueError, match="向量模型"):
        InsightDerivedCommandService(engine).create_job(
            book_id=book, kind="vector", template="default", idempotency_key="index",
        )
    with engine.connect() as conn:
        assert not conn.scalar(select(func.count()).select_from(jobs))


def test_formal_analysis_without_model_access(drafts, insight_platform, monkeypatch):
    monkeypatch.setattr(SettingsResolver, "resolve_insight", lambda *a, **k: pytest.fail("model lookup"))
    engine = insight_platform["engine"]
    book = insight_platform["book"]["id"]
    repo = InsightRepository(engine)
    state = drafts("POST", {}, "new")
    assert state["pendingPages"] == [1, 2]
    assert drafts("POST", {}, "new") == state
    first = batch(state, 1, "甲拾起围巾。")
    saved = drafts("PUT", first, "one")
    assert drafts("PUT", first, "one") == saved
    assert drafts()["draft"]["pendingPages"] == [2]
    assert repo.get_run(saved["runId"])["jobId"] is None
    assert repo.page_detail(page_id=insight_platform["page_ids"][0])["analysis"] is None
    assert drafts(query="?pages=1")["pages"][0]["analysis"]["page_summary"] == "甲拾起围巾。"
    drafts("PUT", batch(state, 2, "过期"), "conflict", 409)
    drafts("publish", summaries(saved), "early", 409)
    InsightReachabilityGarbageCollector(engine, grace=timedelta(0)).collect()
    saved = drafts("PUT", batch(saved, 2, "甲将围巾递给失主。"), "two")
    summary = summaries(saved)
    drafts("publish", {**summary, "sections": summary["sections"][:1]}, "short", 422)
    assert drafts()["missingPages"] == [1, 2]
    final = drafts("publish", summary, "confirmed")
    assert drafts("publish", summary, "confirmed") == final
    assert final["wholeBook"] and final["timeline"] and not drafts()["missingPages"]
    assert "draft" not in drafts()
    assert repo.page_detail(page_id=insight_platform["page_ids"][1])["analysisState"] == "ready"
    derived = InsightDerivedRepository(engine)
    assert derived.qa_status(book_id=book)["reason"] == "vector_missing"
    assert derived.qa_status(book_id=book, mode="global")["available"]
    assert derived.get_timeline(book_id=book)["status"] == "ready"
    assert "物归原主" in derived.book_context(derived.snapshot(book_id=book))["content"]
    for name in ("character_guide", "story_summary", "no_spoiler"):
        assert derived.get_artifact(book_id=book, kind="overview", template=name)["status"] == "ready"
    project = ContinuationRepository(engine).sync_latest(book_id=book, idempotency_key="sync")
    assert project["sourceRunId"] == state["runId"] and project["characters"][0]["name"] == "甲"
    with engine.connect() as conn:
        assert not conn.scalar(select(func.count()).select_from(jobs))


def test_selected_then_incremental_and_correction(drafts, insight_platform):
    part = drafts("POST", {"scope": "page", "pageNumbers": [2]}, "partial")
    drafts("PUT", batch(part, 1, "非目标"), "wrong-page", 409)
    saved = drafts("PUT", batch(part, 2, "乙接过围巾。"), "one")
    assert not drafts("publish", version(saved), "page-only")["wholeBook"]
    fresh = drafts("POST", {}, "increment")
    assert fresh["pendingPages"] == [1] and fresh["reusedCount"] == 1
    drafts("PUT", batch(fresh, 2, "误改已存页"), "protected", 409)
    saved = drafts("PUT", batch(fresh, 1, "乙拾起围巾。"), "fill")
    saved = drafts("PUT", batch(saved, 1, "甲拾起围巾。"), "correct")
    assert drafts("publish", summaries(saved), "complete")["wholeBook"]
    rows = drafts(query="?pages=1,2")["pages"]
    assert [p["analysis"]["page_summary"] for p in rows] == ["甲拾起围巾。", "乙接过围巾。"]
    assert [p["pageId"] for p in rows] == insight_platform["page_ids"]


def replace_first_page(insight_platform):
    engine, root = insight_platform["engine"], insight_platform["data_root"]
    replacement = BytesIO()
    Image.new("RGB", (75, 70), "navy").save(replacement, "PNG")
    ImageImportService(data_root=root, repository=ContentRepository(engine),
                       storage=AssetStorageService(root, engine)).replace_page_source(
        page_id=insight_platform["page_ids"][0], base_source_revision=1,
        upload=BytesIO(replacement.getvalue()), idempotency_key="replace",
    )


def test_recovery_follows_page_identity_across_reorder_and_replacement(drafts, insight_platform):
    saved = saved_pair(drafts)
    content = ContentRepository(insight_platform["engine"])
    first, last = insight_platform["page_ids"]
    chapter = content.list_chapters(insight_platform["book"]["id"])["chapters"][0]
    content.reorder_pages(chapter_id=chapter["id"], ordered_ids=[last, first],
                          base_revision=chapter["pageOrderRevision"])
    drafts("recover", {**version(saved), "baseRevision": 1}, "old", 409)
    fresh = drafts("recover", version(saved), "reordered")
    assert drafts("recover", version(saved), "reordered") == fresh
    assert InsightRepository(insight_platform["engine"]).get_run(saved["runId"])["status"] == "cancelled"
    assert fresh["runId"] != saved["runId"] and fresh["savedCount"] == 2 and not fresh["pendingPages"]
    drafts("PUT", batch(saved, 2, "旧页序"), "wrong", 409)
    read = drafts(query="?pages=1-2")["pages"]
    assert [p["analysis"]["page_summary"] for p in read] == ["乙接回围巾。", "甲拾起围巾。"]
    assert [p["analysis"]["page_number_snapshot"] for p in read] == [1, 2]
    replace_first_page(insight_platform)
    current = drafts("recover", version(fresh), "changed-source")
    assert current["pendingPages"] == [2] and current["savedCount"] == 1
    assert "analysis" not in drafts(query="?pages=2")["pages"][0]
    content.delete_page(first)
    short = drafts("recover", version(current), "deleted")
    assert short["targetCount"] == short["savedCount"] == 1
    assert drafts("publish", dict(version(short), story_summary="乙接过围巾。", events=[], characters=[]),
                  "finish")["wholeBook"]


@pytest.mark.parametrize("scope", ["incremental", "chapter", "page"])
def test_recovery_only_extends_the_requested_scope(drafts, insight_platform, scope):
    book, engine = insight_platform["book"]["id"], insight_platform["engine"]
    chapter = insight_platform["chapter"]["id"]
    content = ContentRepository(engine)
    selector = {"chapter": {"chapterIds": [chapter]}, "page": {"pageNumbers": [1]}}.get(scope, {})
    start = drafts("POST", {"scope": scope, **selector}, "start")
    saved = drafts("PUT", batch(start, 1, "开篇"), "one")
    other = content.create_chapter(book_id=book, title="序章")
    _import_insight_test_page(insight_platform, chapter_id=other["id"], logical_path="pre.png",
                              color=(11, 22, 33), idempotency_key="add")
    content.reorder_chapters(book_id=book, ordered_ids=[other["id"], chapter],
                             base_revision=content.get_book(book)["chapterOrderRevision"])
    resumed = drafts("recover", version(saved), "resume")
    assert resumed["pendingPages"] == {"page": [], "chapter": [3], "incremental": [1, 3]}[scope]
    assert drafts(query="?pages=2")["pages"][0]["analysis"]["page_summary"] == "开篇"
    assert "activeRunId" not in drafts()


def test_pinned_story_survives_gc_after_a_new_publication(drafts, insight_platform):
    book, engine = insight_platform["book"]["id"], insight_platform["engine"]
    drafts("publish", summaries(saved_pair(drafts)), "first")
    continuation = ContinuationRepository(engine)
    project = continuation.sync_latest(book_id=book, idempotency_key="pin")
    source = continuation.story_source(project_id=project["projectId"])
    edit = drafts("POST", {"scope": "page", "pageNumbers": [1]}, "correction")
    saved = drafts("PUT", batch(edit, 1, "新版本。"), "update")
    drafts("publish", summaries(saved), "new")
    assert continuation.bootstrap(book_id=book)["ready"]
    InsightReachabilityGarbageCollector(engine, grace=timedelta(0)).collect()
    view = continuation.bootstrap(book_id=book)
    assert view["ready"] and view["project"] == project
    assert continuation.story_source(project_id=project["projectId"]) == source


def test_replaced_original_not_used_as_an_implicit_reference(drafts, insight_platform):
    book, engine = insight_platform["book"]["id"], insight_platform["engine"]
    drafts("publish", summaries(saved_pair(drafts)), "first")
    continuation = ContinuationRepository(engine)
    project = continuation.sync_latest(book_id=book, idempotency_key="pin")
    replace_first_page(insight_platform)
    view = continuation.bootstrap(book_id=book)
    assert not view["ready"]
    assert set(view["project"]["styleAssetIds"]).issubset(project["styleAssetIds"])


def test_concurrent_publication_and_source_changes(drafts, insight_platform):
    book = insight_platform["book"]["id"]
    engine = insight_platform["engine"]
    run = drafts("POST", {}, "draft")
    InsightAnalysisCommandService(engine).create_analysis_job(
        command={"bookId": book, "scope": "full"}, idempotency_key="web",
    )
    drafts("PUT", batch(run, 1, "不能抢写"), "locked", 423)
    assert _run_job(insight_platform, FakeInsightAlgorithms()) == "completed"
    assert drafts()["draft"]["outdated"]
    drafts("PUT", batch(run, 1, "旧资料"), "stale", 409)
    drafts("recover", version(run), "web-changed", 409)
    drafts("DELETE", version(run), "drop")
    fresh = drafts("POST", {"scope": "page", "pageNumbers": [1]}, "edit")
    assert fresh["reusedCount"] == 1
    saved = drafts("PUT", batch(fresh, 1, "修订"), "edit-page")
    content = ContentRepository(engine)
    chapter = content.list_chapters(book)["chapters"][0]
    content.reorder_pages(chapter_id=chapter["id"], ordered_ids=insight_platform["page_ids"][::-1],
                          base_revision=chapter["pageOrderRevision"])
    drafts("publish", summaries(saved), "moved", 409)
    preview = InsightRepository(engine).page_detail(page_id=insight_platform["page_ids"][0], run_id=saved["runId"])
    assert preview["analysis"]["page_summary"] == "修订"
    drafts("DELETE", version(fresh), "stale-delete", 409)
    assert drafts()["movedPages"] == [1, 2]
    drafts("DELETE", version(saved), "discard")
    assert drafts()["activeRunId"] != saved["runId"]
