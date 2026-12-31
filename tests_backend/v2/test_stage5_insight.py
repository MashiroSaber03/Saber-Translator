from __future__ import annotations

import base64
from copy import deepcopy
from datetime import timedelta
from io import BytesIO
import gc
import json
from pathlib import Path
import sys
import threading
from typing import Any, Mapping, Sequence
import uuid
import zipfile

from PIL import Image, ImageChops
import pytest
from flask import Flask, request
from sqlalchemy import delete, event, insert, select, update
from werkzeug.serving import make_server

from src.backend_v2.content.image_import import ImageImportService
from src.backend_v2.content.repository import ContentRepository
from src.core.config_models import BubbleState
from src.backend_v2.insight.commands import InsightAnalysisCommandService
from src.backend_v2.insight.continuation import (
    ContinuationCommandService,
    DefaultContinuationAlgorithms,
    ContinuationRepository,
    ContinuationWorkerService,
)
from src.backend_v2.insight.derived import (
    InsightDerivedCommandService,
    InsightDerivedRepository,
    InsightDerivedWorkerService,
    InsightVectorStore,
    ProviderDerivedAlgorithms,
)
from src.backend_v2.insight.exports import (
    InsightExportCommandService,
    InsightExportWorkerService,
)
from src.backend_v2.insight.page_schema import (
    InvalidPageAnalysis,
    normalize_page_analysis,
)
from src.backend_v2.insight.qa import (
    DefaultQAApiAlgorithms,
    DefaultQARetrievalAlgorithms,
    InsightQACommandService,
    InsightQAWorkerService,
    QAConflict,
    QAFenced,
    TransientRequestRepository,
    citations_for,
    validate_retrieval_candidates,
)
from src.backend_v2.insight.repository import (
    InsightConflict,
    InsightNotFound,
    InsightRepository,
)
from src.backend_v2.insight.routes import create_insight_blueprint
from src.backend_v2.insight.worker import InsightAnalysisWorkerService
from src.backend_v2.jobs.repository import (
    AttemptFenced,
    JobQueueRepository,
)
from src.backend_v2.jobs.retry import JobRetryService
from src.backend_v2.jobs.worker_loop import JobWorkerLoop
from src.backend_v2.runtime_profile import resolve_runtime_profile
from src.backend_v2.settings.resolver import SettingsResolver
from src.backend_v2.storage.assets import AssetStorageService
from src.backend_v2.storage.database import create_sqlite_engine
from src.backend_v2.storage.defaults import DEFAULT_TEXT_STYLE
from src.backend_v2.storage.epochs import (
    EpochRegistration,
    ProcessEpochRepository,
)
from src.backend_v2.storage.platform_repositories import CredentialEdit, SettingMutation, SettingsRepository
from src.backend_v2.storage.schema import (
    analysis_artifacts,
    analysis_heads,
    analysis_layer_results,
    analysis_page_results,
    analysis_run_targets,
    analysis_runs,
    app_settings,
    assets,
    continuation_character_forms,
    continuation_characters,
    continuation_form_image_versions,
    continuation_image_versions,
    continuation_pages,
    continuation_projects,
    job_asset_inputs,
    job_credential_snapshots,
    jobs,
    metadata,
    page_assets,
    pages,
    provider_settings,
    timeline_versions,
    transient_requests,
    vector_generations,
)


LOCAL_PROFILE = resolve_runtime_profile("local")
from src.backend_v2.storage.seeding import seed_system_records
from src.backend_v2.timestamps import utcnow


@pytest.fixture()
def isolated_chromadb_modules():
    """Keep the real Chroma probe out of later API import-boundary tests."""

    modules_before = set(sys.modules)
    try:
        yield
    finally:
        gc.collect()
        for module_name in set(sys.modules) - modules_before:
            if module_name == "chromadb" or module_name.startswith("chromadb."):
                sys.modules.pop(module_name, None)


class FakeInsightAlgorithms:
    def __init__(self, *, fail_page: int | None = None) -> None:
        self.fail_page = fail_page
        self.calls: list[int] = []
        self.batches: list[tuple[int, ...]] = []
        self.previous_batches: list[tuple[tuple[int, ...], ...]] = []

    def analyze_batch(
        self,
        image_bytes: Sequence[bytes],
        *,
        page_numbers: Sequence[int],
        previous_batches: Sequence[Sequence[Mapping[str, Any]]],
        config: Mapping[str, Any],
    ) -> Mapping[str, Any]:
        assert len(image_bytes) == len(page_numbers)
        self.calls.extend(page_numbers)
        self.batches.append(tuple(page_numbers))
        self.previous_batches.append(
            tuple(
                tuple(int(page["page_number_snapshot"]) for page in batch)
                for batch in previous_batches
            )
        )
        assert config["runId"]
        return {
            "pages": [
                {
                    "page_number": page_number,
                    "page_summary": f"第 {page_number} 页摘要",
                    "key_events": [
                        {
                            "summary": "关键事件",
                            "importance": "high",
                            "event_type": "turn",
                        }
                    ],
                    "continuity_notes": "与前页连续",
                    "warnings": [],
                }
                for page_number in page_numbers
                if page_number != self.fail_page
            ]
        }


class FakeDerivedAlgorithms:
    def build_layer(self, inputs, *, layer, config):
        return {
            "summary": f"{layer['name']}:{len(inputs)}",
            "key_events": [
                dict(event)
                for value in inputs
                for event in value.get("key_events", [])
                if isinstance(event, Mapping)
            ],
        }

    def build_overview(self, context, *, template, config):
        return {"title": template, "content": context}

    def build_timeline(self, pages, *, context, config):
        return {
            "mode": "enhanced",
            "content": {
                "arc": "main",
                "story_summary": "main story",
                "requested_mode": "enhanced",
                "actual_mode": "enhanced",
                "fallback_reason": None,
                "degraded": False,
            },
            "events": [{"summary": "event", "page_ids": [pages[0]["pageId"]]}],
            "characters": [
                {
                    "name": "Saber",
                    "description": "main character",
                    "first_page": pages[0]["pageNumber"],
                    "key_moments": [],
                }
            ],
        }

    def embed_documents(self, documents, *, config):
        return [[float(index + 1), 0.5] for index, _ in enumerate(documents)]


class FakeVectorStore:
    def __init__(self) -> None:
        self.publications: list[dict[str, Any]] = []

    def publish_batches(self, **kwargs) -> dict[str, object]:
        page_batches = list(kwargs.pop("page_batches"))
        event_batches = list(kwargs.pop("event_batches"))
        self.publications.append(
            {
                **kwargs,
                "page_records": [row for records, _ in page_batches for row in records],
                "event_records": [row for records, _ in event_batches for row in records],
            }
        )
        return {
            "pageCount": int(kwargs["expected_page_count"]),
            "eventCount": int(kwargs["expected_event_count"]),
        }


class CheckpointingFakeVectorStore:
    def __init__(
        self,
        *,
        queue: JobQueueRepository,
        job_id: str,
        control: str | None = None,
        control_after_batches: bool = False,
    ) -> None:
        self.queue = queue
        self.job_id = job_id
        self.control = control
        self.control_after_batches = control_after_batches
        self.calls: list[dict[str, object]] = []

    def publish_batches(self, **kwargs) -> dict[str, object]:
        callback = kwargs["on_batch"]
        page_count = int(kwargs["initial_page_count"])
        event_count = int(kwargs["initial_event_count"])
        self.calls.append(
            {
                "resume": bool(kwargs["resume"]),
                "initialPageCount": page_count,
                "initialEventCount": event_count,
            }
        )
        control_sent = False
        for kind, batches in (
            ("pages", kwargs["page_batches"]),
            ("events", kwargs["event_batches"]),
        ):
            for records, _embeddings in batches:
                if kind == "pages":
                    page_count += len(records)
                    count = page_count
                else:
                    event_count += len(records)
                    count = event_count
                if self.control and not self.control_after_batches and not control_sent:
                    control_sent = True
                    if self.control == "pause":
                        self.queue.request_pause(self.job_id)
                    else:
                        self.queue.request_cancel(self.job_id)
                callback(kind, count)
        if self.control and self.control_after_batches:
            if self.control == "pause":
                self.queue.request_pause(self.job_id)
            else:
                self.queue.request_cancel(self.job_id)
            callback("events", event_count)
        return {
            "pageCount": page_count,
            "eventCount": event_count,
        }


class FakeContinuationAlgorithms:
    def __init__(self) -> None:
        self.script_contexts: list[Mapping[str, Any]] = []
        self.image_reference_paths: list[tuple[Path, ...]] = []
        self.image_prompts: list[str] = []

    def generate_script(self, *, context, config):
        self.script_contexts.append(context)
        return "第1页：新的开始\n第2页：继续前进"

    def generate_page(self, *, ordinal, script, previous, config):
        return {
            "storyText": f"第 {ordinal} 页剧情",
            "continuityText": (
                str(previous.get("storyText", "")) if previous else "原作结尾"
            ),
            "dialogueText": "对白",
            "characters": ["Saber"],
            "finalPrompt": f"page {ordinal}",
            "status": "ready",
        }

    def generate_image(self, *, prompt, reference_paths, config, size=None):
        self.image_prompts.append(prompt)
        self.image_reference_paths.append(tuple(reference_paths))
        payload = BytesIO()
        with Image.new("RGB", (48, 64), (120, 80, 160)) as image:
            image.save(payload, format="PNG")
        return payload.getvalue()


class FakeQARetrievalAlgorithms:
    def embed_queries(self, queries, *, config):
        return [[float(index + 1), 0.25] for index, _ in enumerate(queries)]


def _insight_openai_options(temperature: float | None) -> dict[str, object]:
    return {
        "request": {
            "force_json_output": False,
            "temperature": temperature,
            "extra_body": {},
        },
        "execution": {
            "use_stream": False,
            "rpm_limit": 0,
            "transport_retries": 1,
            "business_retries": 0,
        },
    }


class FakeQAApiAlgorithms:
    def __init__(self) -> None:
        self.rerank_calls = 0

    def rerank(self, *, question, candidates, top_k, config):
        self.rerank_calls += 1
        return list(candidates)[:top_k]

    def stream_answer(
        self,
        *,
        question,
        candidates,
        config,
        cancelled,
    ):
        yield "答案"
        yield "内容"


def test_qa_reasoning_queries_are_embedded_in_bounded_requests(
    monkeypatch,
) -> None:
    calls: list[list[str]] = []

    async def fake_embed(_transport, request):
        calls.append(list(request.inputs))
        return [[float(len(calls)), 0.25]]

    monkeypatch.setattr(
        "src.shared.ai_transport.AsyncOpenAICompatibleTransport.embed",
        fake_embed,
    )
    result = DefaultQARetrievalAlgorithms().embed_queries(
        ["原问题", "推理问题一", "推理问题二"],
        config={
                "embedding": {
                    "provider": "siliconflow",
                    "model_name": "embedding-model",
                    "api_key": "test-key",
                    "custom_base_url": "",
                    "rpm_limit": 0,
                    "transport_retries": 1,
                    "business_retries": 0,
                    "timeout_seconds": 0,
                }
        },
    )

    assert calls == [["原问题"], ["推理问题一"], ["推理问题二"]]
    assert result == [[1.0, 0.25], [2.0, 0.25], [3.0, 0.25]]


@pytest.fixture()
def insight_platform(tmp_path: Path):
    data_root = tmp_path / "data-v2"
    data_root.mkdir()
    engine = create_sqlite_engine(data_root / "saber.sqlite3")
    metadata.create_all(engine)
    seed_system_records(engine)
    with engine.begin() as connection:
        insight_row = connection.execute(
            select(app_settings.c.payload_json).where(
                app_settings.c.domain == "insight"
            )
        ).scalar_one()
        insight_payload = json.loads(insight_row)
        insight_payload["vlm"] = {"provider": "ollama"}
        insight_payload["chat"] = {"provider": "ollama"}
        insight_payload["embedding"] = {"provider": "ollama"}
        connection.execute(
            update(app_settings)
            .where(app_settings.c.domain == "insight")
            .values(payload_json=json.dumps(insight_payload))
        )
        connection.execute(
            insert(provider_settings),
            [
                {
                    "domain": "insight_vlm",
                    "provider": "ollama",
                    "payload_json": json.dumps(
                        {
                            "modelName": "fake-vlm",
                            "customBaseUrl": "",
                            "openaiOptions": _insight_openai_options(0.3),
                            "imageMaxSize": 0,
                        }
                    ),
                },
                {
                    "domain": "insight_chat",
                    "provider": "ollama",
                    "payload_json": json.dumps(
                        {
                            "modelName": "fake-chat",
                            "customBaseUrl": "",
                            "openaiOptions": _insight_openai_options(None),
                        }
                    ),
                },
                {
                    "domain": "insight_embedding",
                    "provider": "ollama",
                    "payload_json": json.dumps(
                        {
                            "modelName": "fake-embedding",
                            "customBaseUrl": "",
                            "rpmLimit": 0,
                            "transportRetries": 1,
                            "businessRetries": 0,
                            "timeoutSeconds": 0,
                        }
                    ),
                },
            ],
        )
    content = ContentRepository(engine)
    book = content.create_book(title="Insight Book")
    chapter = content.create_chapter(
        book_id=str(book["id"]),
        title="Chapter",
    )
    storage = AssetStorageService(data_root, engine)
    importer = ImageImportService(
        data_root=data_root,
        repository=content,
        storage=storage,
    )
    page_ids: list[str] = []
    for index, color in enumerate(((255, 255, 255), (240, 240, 240)), 1):
        payload = BytesIO()
        with Image.new("RGB", (64, 64), color) as image:
            image.save(payload, format="PNG")
        imported, _ = importer.import_page(
            chapter_id=str(chapter["id"]),
            logical_path=f"page-{index}.png",
            text_style=dict(DEFAULT_TEXT_STYLE),
            upload=BytesIO(payload.getvalue()),
            idempotency_key=f"page-{index}",
        )
        page_ids.append(str(imported["page"]["id"]))
    epoch_id = str(uuid.uuid4())
    ProcessEpochRepository(engine).register(
        EpochRegistration(epoch_id, "worker", "worker", 555)
    )
    try:
        yield {
            "data_root": data_root,
            "engine": engine,
            "book": book,
            "chapter": chapter,
            "page_ids": page_ids,
            "epoch_id": epoch_id,
        }
    finally:
        engine.dispose()


def _import_insight_test_page(
    platform,
    *,
    chapter_id: str,
    logical_path: str,
    color: tuple[int, int, int],
    idempotency_key: str,
) -> str:
    payload = BytesIO()
    with Image.new("RGB", (64, 64), color) as image:
        image.save(payload, format="PNG")
    imported, _ = ImageImportService(
        data_root=platform["data_root"],
        repository=ContentRepository(platform["engine"]),
        storage=AssetStorageService(
            platform["data_root"],
            platform["engine"],
        ),
    ).import_page(
        chapter_id=chapter_id,
        logical_path=logical_path,
        text_style=dict(DEFAULT_TEXT_STYLE),
        upload=BytesIO(payload.getvalue()),
        idempotency_key=idempotency_key,
    )
    return str(imported["page"]["id"])


def _run_job(platform, algorithms: FakeInsightAlgorithms, derived_algorithms=None) -> str:
    queue = JobQueueRepository(platform["engine"])
    service = InsightAnalysisWorkerService(
        data_root=platform["data_root"],
        engine=platform["engine"],
        jobs=queue,
        algorithms=algorithms,
    )
    derived = InsightDerivedWorkerService(
        data_root=platform["data_root"],
        engine=platform["engine"],
        jobs=queue,
        algorithms=derived_algorithms or FakeDerivedAlgorithms(),
        vector_store=FakeVectorStore(),
    )
    fence = queue.claim_next(worker_epoch_id=platform["epoch_id"])
    if fence is None:
        fence = queue.claim_next(worker_epoch_id=platform["epoch_id"])
    assert fence is not None
    while (step := queue.next_step(fence)) is not None:
        try:
            if (
                str(step["stepKind"]).startswith("insight_build_layer_")
                or str(step["stepKind"]).startswith("insight_stage_")
            ):
                result = derived.handle(fence, step)
            else:
                result = service.handle(fence, step)
        except AttemptFenced:
            raise
        except Exception as exc:
            queue.fail_step(fence, step_id=step["stepId"], code="STEP_FAILED", message=str(exc))
            continue
        assert result["__already_published__"]
    final = queue.finish_if_complete(fence)
    assert final is not None
    return final


@pytest.mark.parametrize("failure", ("one_group", "all_groups", "overview", "embedding"))
def test_analysis_keeps_successes_and_continues_after_postprocessing_failure(insight_platform, failure):
    platform = insight_platform
    book_id = str(platform["book"]["id"])
    with platform["engine"].begin() as connection:
        settings = json.loads(connection.execute(select(app_settings.c.payload_json).where(
            app_settings.c.domain == "insight",
        )).scalar_one())
        settings["analysis"]["batch"]["layers"][0]["unitsPerGroup"] = 1
        connection.execute(update(app_settings).where(app_settings.c.domain == "insight")
                           .values(payload_json=json.dumps(settings)))

    class FailingDerived(FakeDerivedAlgorithms):
        calls = 0

        def build_layer(self, inputs, *, layer, config):
            self.calls += 1
            if failure == "all_groups" or (failure == "one_group" and self.calls == 1):
                raise ValueError("simulated summary failure")
            return super().build_layer(inputs, layer=layer, config=config)

        def build_overview(self, pages, *, template, config):
            if failure == "overview" and template == "no_spoiler":
                raise ValueError("simulated overview failure")
            return super().build_overview(pages, template=template, config=config)

        def embed_documents(self, documents, *, config):
            if failure == "embedding":
                raise ValueError("simulated embedding failure")
            return super().embed_documents(documents, config=config)

    accepted = InsightAnalysisCommandService(platform["engine"]).create_analysis_job(
        command={"bookId": book_id, "scope": "full"}, idempotency_key=f"partial-{failure}",
    )
    derived_algorithms = FailingDerived()
    assert _run_job(platform, FakeInsightAlgorithms(), derived_algorithms) == "completed_with_errors"
    # Recreate repositories, as after a refresh: persisted pages and independent outputs survive.
    repository = InsightRepository(platform["engine"])
    run = repository.get_run(accepted["runId"])
    assert run["status"] == "completed_with_errors"
    assert run["successCount"] == 2
    for page_id in platform["page_ids"]:
        assert repository.page_detail(page_id=page_id)["analysisState"] == "ready"
    derived = InsightDerivedRepository(platform["engine"])
    assert derived.get_artifact(book_id=book_id, kind="compressed_context", template="default")["status"] == "degraded"
    assert derived.get_artifact(book_id=book_id, kind="overview", template="story_summary")["status"] == "degraded"
    assert derived.get_timeline(book_id=book_id)["status"] == "degraded"
    if failure == "one_group":
        with platform["engine"].connect() as connection:
            indices = list(connection.execute(select(analysis_layer_results.c.unit_index).where(
                analysis_layer_results.c.run_id == accepted["runId"],
                analysis_layer_results.c.layer_index == 0,
            )).scalars())
        assert indices == [1]
    retried = JobRetryService(platform["engine"], profile=LOCAL_PROFILE).retry(
        job_id=accepted["jobIds"][0], failed_only=True, strategy="original",
        idempotency_key=f"repair-{failure}",
    )
    algorithms = FakeInsightAlgorithms()
    assert _run_job(platform, algorithms) == "completed"
    assert algorithms.calls == []
    assert repository.get_run(retried["runId"])["successCount"] == 2


def test_successful_page_is_visible_before_postprocessing(insight_platform):
    platform = insight_platform
    InsightAnalysisCommandService(platform["engine"]).create_analysis_job(
        command={"bookId": platform["book"]["id"], "scope": "full"},
        idempotency_key="publish-page-immediately",
    )
    queue = JobQueueRepository(platform["engine"])
    fence = queue.claim_next(worker_epoch_id=platform["epoch_id"])
    assert fence is not None
    step = queue.next_step(fence)
    service = InsightAnalysisWorkerService(
        data_root=platform["data_root"], engine=platform["engine"],
        jobs=queue, algorithms=FakeInsightAlgorithms(),
    )
    service.handle(fence, step)
    detail = InsightRepository(platform["engine"]).page_detail(page_id=step["pageId"])
    assert detail["analysis"] is not None
    assert detail["preview"] is False


def test_reanalysis_does_not_batch_noncontiguous_pages_through_reused_results(insight_platform):
    platform = insight_platform
    commands = InsightAnalysisCommandService(platform["engine"])
    extra = [
        _import_insight_test_page(platform, chapter_id=platform["chapter"]["id"],
                                 logical_path=f"reused-{i}.png", color=(i, 80, 90),
                                 idempotency_key=f"reused-{i}") for i in (3, 4)
    ]
    commands.create_analysis_job(command={"bookId": platform["book"]["id"], "scope": "full"},
                                 idempotency_key="reused-base")
    assert _run_job(platform, FakeInsightAlgorithms()) == "completed"
    commands.create_analysis_job(command={"bookId": platform["book"]["id"], "scope": "page",
                                         "pageIds": [platform["page_ids"][0], extra[1]]},
                                 idempotency_key="reused-local")
    algorithms = FakeInsightAlgorithms()
    assert _run_job(platform, algorithms) == "completed"
    assert algorithms.batches == [(1,), (4,)]


def test_book_context_reused_by_jobs_and_rebuilt_locally_for_old_books(insight_platform, monkeypatch):
    platform = insight_platform
    book = platform["book"]["id"]
    engine = platform["engine"]
    contexts = []

    class Capture(FakeDerivedAlgorithms):
        def build_overview(self, context, *, template, config):
            contexts.append(context)
            return super().build_overview(context, template=template, config=config)

        def build_timeline(self, pages, *, context, config):
            contexts.append(context)
            return super().build_timeline(pages, context=context, config=config)

    InsightAnalysisCommandService(engine).create_analysis_job(
        command={"bookId": book, "scope": "full"}, idempotency_key="same-source",
    )
    assert _run_job(platform, FakeInsightAlgorithms(), Capture()) == "completed"
    repository = InsightDerivedRepository(engine)
    frozen = repository.snapshot(book_id=book)
    full = repository.book_context(frozen)
    assert contexts == [full["content"]] * 3
    assert "第 2 页摘要" in full["content"]
    before = repository.book_context(frozen, through_page=1)["content"]
    assert "第 1 页摘要" in before and "第 2 页摘要" not in before
    assert "全书总结" not in before

    # Replace only the derived artifact with a legacy model summary. No new VLM call is needed.
    with engine.begin() as connection:
        connection.execute(update(analysis_artifacts).where(
            analysis_artifacts.c.book_id == book,
            analysis_artifacts.c.kind == "compressed_context",
        ).values(payload_json=json.dumps({"summary": "old summary"})))
    assert repository.book_context(frozen) == full
    monkeypatch.setattr("src.backend_v2.insight.book_context.assemble",
                        lambda *a, **k: pytest.fail("a complete asset was recomputed"))
    assert repository.book_context(frozen) == full
    assert repository.get_artifact(book_id=book, kind="compressed_context", template="default")["payload"] == full


def test_partial_analysis_context_is_readable_without_analyzing_other_pages(insight_platform):
    platform = insight_platform
    accepted = InsightAnalysisCommandService(platform["engine"]).create_analysis_job(
        command={"bookId": platform["book"]["id"], "scope": "page",
                 "pageIds": [platform["page_ids"][0]]}, idempotency_key="read-partial-context",
    )
    assert _run_job(platform, FakeInsightAlgorithms()) == "completed"
    repository = InsightDerivedRepository(platform["engine"])
    frozen = repository.snapshot(book_id=platform["book"]["id"])
    assert len(frozen.pages) == 1
    assert "缺少分析" in repository.book_context(frozen)["content"]
    artifact = repository.get_artifact(book_id=platform["book"]["id"], kind="compressed_context", template="default")
    assert artifact["runId"] == accepted["runId"]
    assert artifact["status"] == "degraded"


@pytest.mark.parametrize("scope", ("full", "incremental", "chapter", "page"))
def test_every_analysis_mode_builds_global_artifacts(insight_platform, scope):
    platform = insight_platform
    book_id = str(platform["book"]["id"])
    command = {"bookId": book_id, "scope": scope}
    if scope == "chapter":
        command["chapterIds"] = [str(platform["chapter"]["id"])]
    if scope == "page":
        command["pageIds"] = list(platform["page_ids"])
    accepted = InsightAnalysisCommandService(platform["engine"]).create_analysis_job(
        command=command, idempotency_key=f"unified-{scope}",
    )
    algorithms = FakeInsightAlgorithms()
    assert _run_job(platform, algorithms) == "completed"
    assert sorted(algorithms.calls) == [1, 2]
    derived = InsightDerivedRepository(platform["engine"])
    for kind, template in (("compressed_context", "default"), ("overview", "no_spoiler"),
                           ("overview", "story_summary")):
        artifact = derived.get_artifact(book_id=book_id, kind=kind, template=template)
        assert artifact["status"] == "ready"
        assert artifact["runId"] == accepted["runId"]
    assert derived.get_timeline(book_id=book_id)["status"] == "ready"
    with platform["engine"].connect() as connection:
        assert connection.execute(select(vector_generations.c.page_count).where(
            vector_generations.c.book_id == book_id, vector_generations.c.is_active.is_(True),
        )).scalar_one() == 2


def test_incremental_without_new_pages_repairs_missing_global_context(insight_platform):
    platform = insight_platform
    book_id = str(platform["book"]["id"])
    commands = InsightAnalysisCommandService(platform["engine"])
    commands.create_analysis_job(command={"bookId": book_id, "scope": "full"},
                                 idempotency_key="repair-baseline")
    assert _run_job(platform, FakeInsightAlgorithms()) == "completed"
    with platform["engine"].begin() as connection:
        connection.execute(delete(analysis_artifacts).where(
            analysis_artifacts.c.book_id == book_id,
            analysis_artifacts.c.kind == "compressed_context",
        ))
    accepted = commands.create_analysis_job(
        command={"bookId": book_id, "scope": "incremental"}, idempotency_key="repair-only",
    )
    algorithms = FakeInsightAlgorithms()
    assert _run_job(platform, algorithms) == "completed"
    assert algorithms.calls == []
    derived = InsightDerivedRepository(platform["engine"])
    artifact = derived.get_artifact(book_id=book_id, kind="compressed_context", template="default")
    assert artifact["status"] == "ready"
    assert artifact["runId"] == accepted["runId"]
    assert len(derived.snapshot(book_id=book_id).pages) == 2

    # Exercise the exact Studio endpoint which rejected the user's completed book.
    from src.backend_v2.api.app import ApiSettings, create_api_app
    from src.backend_v2.runtime_identity import RuntimeIdentity
    from src.backend_v2.studio.repository import StudioRepository

    document = StudioRepository(platform["engine"]).create_document(book_id=book_id, title="Saber")
    app = create_api_app(ApiSettings(
        data_root=platform["data_root"], engine=platform["engine"],
        identity=RuntimeIdentity(epoch_id="repair-context-api", epoch_token="test-only", test_mode=True),
    ))
    response = app.test_client().post(
        f"/api/v2/studio/documents/{document['id']}/generate",
        json={"baseRevision": document["revision"], "section": "full"},
        headers={"Idempotency-Key": "repaired-studio-generate"},
    )
    assert response.status_code == 202, response.get_json()


def test_page_reanalysis_keeps_other_chapters_in_global_context(insight_platform):
    platform = insight_platform
    book_id = str(platform["book"]["id"])
    other = ContentRepository(platform["engine"]).create_chapter(
        book_id=book_id, title="Other",
    )
    _import_insight_test_page(platform, chapter_id=other["id"], logical_path="other.png",
                              color=(20, 30, 40), idempotency_key="global-other-page")
    commands = InsightAnalysisCommandService(platform["engine"])
    commands.create_analysis_job(command={"bookId": book_id, "scope": "full"},
                                 idempotency_key="global-baseline")
    assert _run_job(platform, FakeInsightAlgorithms()) == "completed"
    commands.create_analysis_job(command={"bookId": book_id, "scope": "page",
        "pageIds": [platform["page_ids"][0]]}, idempotency_key="global-one-page")
    algorithms = FakeInsightAlgorithms()
    assert _run_job(platform, algorithms) == "completed"
    assert algorithms.calls == [1]
    snapshot = InsightDerivedRepository(platform["engine"]).snapshot(book_id=book_id)
    assert [page["pageNumber"] for page in snapshot.pages] == [1, 2, 3]
    with platform["engine"].connect() as connection:
        assert connection.execute(select(vector_generations.c.page_count).where(
            vector_generations.c.book_id == book_id, vector_generations.c.is_active.is_(True),
        )).scalar_one() == 3


def test_chapter_summaries_aggregate_in_sql_and_keep_empty_chapters(
    insight_platform,
) -> None:
    platform = insight_platform
    empty_chapter = ContentRepository(platform["engine"]).create_chapter(
        book_id=str(platform["book"]["id"]),
        title="Empty Chapter",
    )
    repository = InsightRepository(platform["engine"])

    initial = repository.list_chapters(str(platform["book"]["id"]))["items"]
    assert initial == [
        {
            "chapterId": str(platform["chapter"]["id"]),
            "title": "Chapter",
            "ordinal": 1,
            "pageCount": 2,
            "analysisCounts": {
                "ready": 0,
                "stale": 0,
                "running": 0,
                "failed": 0,
                "not_analyzed": 2,
            },
        },
        {
            "chapterId": str(empty_chapter["id"]),
            "title": "Empty Chapter",
            "ordinal": 2,
            "pageCount": 0,
            "analysisCounts": {
                "ready": 0,
                "stale": 0,
                "running": 0,
                "failed": 0,
                "not_analyzed": 0,
            },
        },
    ]

    InsightAnalysisCommandService(platform["engine"]).create_analysis_job(
        command={
            "bookId": str(platform["book"]["id"]),
            "scope": "page",
            "pageIds": [platform["page_ids"][0]],
        },
        idempotency_key="chapter-summary-page-analysis",
    )
    _run_job(platform, FakeInsightAlgorithms())

    updated = repository.list_chapters(str(platform["book"]["id"]))["items"]
    assert updated[0]["analysisCounts"] == {
        "ready": 1,
        "stale": 0,
        "running": 0,
        "failed": 0,
        "not_analyzed": 1,
    }


def test_validation_failure_persists_failed_run_state(
    insight_platform,
    monkeypatch,
) -> None:
    platform = insight_platform
    accepted = InsightAnalysisCommandService(
        platform["engine"]
    ).create_analysis_job(
        command={
            "bookId": str(platform["book"]["id"]),
            "scope": "full",
        },
        idempotency_key="validation-failure-run-state",
    )
    queue = JobQueueRepository(platform["engine"])
    service = InsightAnalysisWorkerService(
        data_root=platform["data_root"],
        engine=platform["engine"],
        jobs=queue,
        algorithms=FakeInsightAlgorithms(),
    )
    fence = queue.claim_next(worker_epoch_id=platform["epoch_id"])
    assert fence is not None
    while True:
        validate_step = queue.next_step(fence)
        assert validate_step is not None
        if validate_step["stepKind"] != "insight_analyze_batch":
            break
        service.handle(fence, validate_step)
    assert validate_step["stepKind"] == "insight_validate_run"

    def no_valid_sources(_connection, *, run_id: str) -> dict[str, object]:
        return {"runId": run_id, "successCount": 0}

    monkeypatch.setattr(
        InsightRepository,
        "validate_run_sources",
        staticmethod(no_valid_sources),
    )

    result = service.handle(fence, validate_step)

    assert result == {
        "runId": accepted["runId"],
        "failed": True,
        "__already_published__": True,
    }
    with platform["engine"].connect() as connection:
        assert connection.execute(
            select(analysis_runs.c.status).where(
                analysis_runs.c.id == accepted["runId"]
            )
        ).scalar_one() == "failed"


def test_analysis_rejects_incomplete_vlm_settings_before_queue(
    insight_platform,
) -> None:
    platform = insight_platform
    with platform["engine"].begin() as connection:
        connection.execute(
            update(provider_settings)
            .where(
                provider_settings.c.domain == "insight_vlm",
                provider_settings.c.provider == "ollama",
            )
            .values(payload_json="{}")
        )

    with pytest.raises(
        ValueError,
        match=r"provider_settings\.insight_vlm.*missing=.*modelName",
    ):
        InsightAnalysisCommandService(
            platform["engine"]
        ).create_analysis_job(
            command={
                "bookId": str(platform["book"]["id"]),
                "scope": "page",
                "pageIds": [platform["page_ids"][0]],
            },
            idempotency_key="missing-vlm-model",
        )

    with platform["engine"].connect() as connection:
        assert connection.execute(
            select(jobs.c.id).where(jobs.c.kind == "insight_analysis")
        ).scalar_one_or_none() is None


def test_insight_chat_and_vision_use_independent_frozen_configs(
    insight_platform,
) -> None:
    platform = insight_platform
    config = SettingsResolver(platform["engine"]).resolve_insight(
        book_id=str(platform["book"]["id"]),
        scope="full",
    )

    assert config["chat"]["provider"] == config["vlm"]["provider"] == "ollama"
    assert config["chat"]["model_name"] == "fake-chat"
    assert config["vlm"]["model_name"] == "fake-vlm"
    assert "image_max_size" not in config["chat"]


def _run_derived_job(
    platform,
    *,
    algorithms: FakeDerivedAlgorithms,
    vector_store: FakeVectorStore | None = None,
) -> str:
    queue = JobQueueRepository(platform["engine"])
    service = InsightDerivedWorkerService(
        data_root=platform["data_root"],
        engine=platform["engine"],
        jobs=queue,
        algorithms=algorithms,
        vector_store=vector_store,
    )
    fence = queue.claim_next(worker_epoch_id=platform["epoch_id"])
    if fence is None:
        fence = queue.claim_next(worker_epoch_id=platform["epoch_id"])
    assert fence is not None
    while (step := queue.next_step(fence)) is not None:
        result = service.handle(fence, step)
        assert result["__already_published__"]
    final = queue.finish_if_complete(fence)
    assert final is not None
    return final


def test_full_analysis_freezes_assets_and_publishes_canonical_results(
    insight_platform,
    monkeypatch,
) -> None:
    platform = insight_platform
    command = InsightAnalysisCommandService(platform["engine"])
    accepted = command.create_analysis_job(
        command={
            "bookId": str(platform["book"]["id"]),
            "scope": "full",
        },
        idempotency_key="full-1",
    )
    monkeypatch.setattr(
        command,
        "_resolve_targets",
        lambda **_kwargs: pytest.fail(
            "idempotent replay reread current Insight targets"
        ),
    )
    replay = command.create_analysis_job(
        command={
            "bookId": str(platform["book"]["id"]),
            "scope": "full",
        },
        idempotency_key="full-1",
    )
    assert replay == accepted
    algorithms = FakeInsightAlgorithms()
    assert _run_job(platform, algorithms) == "completed"
    assert algorithms.batches == [(1, 2)]
    assert algorithms.previous_batches == [()]

    validation_statements: list[str] = []

    def record_validation_statement(
        _connection,
        _cursor,
        statement: str,
        _parameters,
        _context,
        _executemany,
    ) -> None:
        validation_statements.append(statement.upper())

    event.listen(
        platform["engine"],
        "before_cursor_execute",
        record_validation_statement,
    )
    try:
        with platform["engine"].begin() as connection:
            InsightRepository.validate_run_sources(
                connection,
                run_id=str(accepted["runId"]),
            )
    finally:
        event.remove(
            platform["engine"],
            "before_cursor_execute",
            record_validation_statement,
        )
    assert sum(
        "FROM PAGE_ASSETS JOIN ASSETS" in statement
        for statement in validation_statements
    ) == 1

    with platform["engine"].connect() as connection:
        run = connection.execute(
            select(analysis_runs).where(
                analysis_runs.c.id == accepted["runId"]
            )
        ).mappings().one()
        payloads = list(
            connection.execute(
                select(analysis_page_results.c.payload_json)
                .where(analysis_page_results.c.run_id == accepted["runId"])
                .order_by(analysis_page_results.c.page_number_snapshot)
            ).scalars()
        )
        head_count = connection.execute(
            select(analysis_heads.c.id).where(
                analysis_heads.c.book_id == platform["book"]["id"]
            )
        ).all()
        frozen_assets = connection.execute(
            select(job_asset_inputs.c.asset_id).where(
                job_asset_inputs.c.job_id == accepted["jobIds"][0]
            )
        ).all()
        layer_indices = set(
            connection.execute(
                select(analysis_layer_results.c.layer_index).where(
                    analysis_layer_results.c.run_id == accepted["runId"],
                    analysis_layer_results.c.status == "published",
                )
            ).scalars()
        )
        active_artifacts = set(
            connection.execute(
                select(
                    analysis_artifacts.c.kind,
                    analysis_artifacts.c.template,
                ).where(
                    analysis_artifacts.c.run_id == accepted["runId"],
                    analysis_artifacts.c.is_active.is_(True),
                )
            )
        )
        active_timeline = connection.execute(
            select(timeline_versions.c.run_id).where(
                timeline_versions.c.is_active.is_(True)
            )
        ).scalar_one()
        active_vector = connection.execute(
            select(vector_generations.c.run_id).where(
                vector_generations.c.is_active.is_(True)
            )
        ).scalar_one()
    assert run["status"] == "completed"
    assert (run["success_count"], run["failed_count"]) == (2, 0)
    assert len(head_count) == 3  # one book head plus two page heads
    assert len(frozen_assets) == 2
    assert layer_indices == {0, 1, 2}
    assert active_artifacts == {
        ("compressed_context", "default"),
        ("overview", "no_spoiler"),
        ("overview", "story_summary"),
    }
    assert active_timeline == accepted["runId"]
    assert active_vector == accepted["runId"]
    assert all("schema_version" not in json.loads(payload) for payload in payloads)
    assert all('"scene"' not in payload for payload in payloads)
    assert all('"dialogues"' not in payload for payload in payloads)
    assert all('"characters"' not in payload for payload in payloads)


def test_full_analysis_passes_previous_batch_context_to_vlm(
    insight_platform,
) -> None:
    platform = insight_platform
    content = ContentRepository(platform["engine"])
    importer = ImageImportService(
        data_root=platform["data_root"],
        repository=content,
        storage=AssetStorageService(platform["data_root"], platform["engine"]),
    )
    for index, color in enumerate(((220, 220, 220), (200, 200, 200)), 3):
        payload = BytesIO()
        with Image.new("RGB", (64, 64), color) as image:
            image.save(payload, format="PNG")
        importer.import_page(
            chapter_id=str(platform["chapter"]["id"]),
            logical_path=f"page-{index}.png",
            text_style=dict(DEFAULT_TEXT_STYLE),
            upload=BytesIO(payload.getvalue()),
            idempotency_key=f"context-page-{index}",
        )
    with platform["engine"].begin() as connection:
        row = connection.execute(
            select(
                app_settings.c.payload_json,
                app_settings.c.revision,
            ).where(app_settings.c.domain == "insight")
        ).mappings().one()
        payload = json.loads(row["payload_json"])
        batch = payload.setdefault("analysis", {}).setdefault("batch", {})
        batch["layers"][0]["unitsPerGroup"] = 1
        batch["contextBatchCount"] = 2
        connection.execute(
            update(app_settings)
            .where(app_settings.c.domain == "insight")
            .values(
                payload_json=json.dumps(payload, separators=(",", ":")),
                revision=int(row["revision"]) + 1,
            )
        )

    InsightAnalysisCommandService(platform["engine"]).create_analysis_job(
        command={
            "bookId": str(platform["book"]["id"]),
            "scope": "full",
        },
        idempotency_key="batch-context",
    )
    algorithms = FakeInsightAlgorithms(fail_page=2)
    assert _run_job(platform, algorithms) == "completed_with_errors"
    assert algorithms.batches == [(1,), (2,), (3,), (4,)]
    assert algorithms.previous_batches == [
        (),
        ((1,),),
        ((1,),),
        ((1,), (3,)),
    ]


def test_full_analysis_groups_by_page_across_chapters(
    insight_platform,
) -> None:
    platform = insight_platform
    second_chapter = ContentRepository(platform["engine"]).create_chapter(
        book_id=str(platform["book"]["id"]),
        title="Second Chapter",
    )
    for index, color in enumerate(((210, 190, 190), (190, 210, 190)), 3):
        _import_insight_test_page(
            platform,
            chapter_id=str(second_chapter["id"]),
            logical_path=f"aligned-page-{index}.png",
            color=color,
            idempotency_key=f"aligned-page-{index}",
        )
    with platform["engine"].begin() as connection:
        row = connection.execute(
            select(
                app_settings.c.payload_json,
                app_settings.c.revision,
            ).where(app_settings.c.domain == "insight")
        ).mappings().one()
        payload = json.loads(row["payload_json"])
        batch = payload.setdefault("analysis", {}).setdefault("batch", {})
        batch["layers"][0]["unitsPerGroup"] = 3
        connection.execute(
            update(app_settings)
            .where(app_settings.c.domain == "insight")
            .values(
                payload_json=json.dumps(payload, separators=(",", ":")),
                revision=int(row["revision"]) + 1,
            )
        )

    InsightAnalysisCommandService(platform["engine"]).create_analysis_job(
        command={"bookId": str(platform["book"]["id"]), "scope": "full"},
        idempotency_key="chapter-aligned-full-analysis",
    )
    algorithms = FakeInsightAlgorithms()
    assert _run_job(platform, algorithms) == "completed"
    assert algorithms.batches == [(1, 2, 3), (4,)]
    assert algorithms.previous_batches == [(), ((1, 2, 3),)]


def test_adjacent_chapter_selection_shares_a_batch(
    insight_platform,
) -> None:
    platform = insight_platform
    second_chapter = ContentRepository(platform["engine"]).create_chapter(
        book_id=str(platform["book"]["id"]),
        title="Second Chapter",
    )
    for index, color in enumerate(((180, 180, 220), (170, 170, 210)), 3):
        _import_insight_test_page(
            platform,
            chapter_id=str(second_chapter["id"]),
            logical_path=f"chapter-page-{index}.png",
            color=color,
            idempotency_key=f"chapter-page-{index}",
        )

    InsightAnalysisCommandService(platform["engine"]).create_analysis_job(
        command={
            "bookId": str(platform["book"]["id"]),
            "scope": "chapter",
            "chapterIds": [
                str(platform["chapter"]["id"]),
                str(second_chapter["id"]),
            ],
        },
        idempotency_key="separate-chapter-analysis",
    )
    algorithms = FakeInsightAlgorithms()
    assert _run_job(platform, algorithms) == "completed"
    assert algorithms.batches == [(1, 2, 3, 4)]
    assert algorithms.previous_batches == [()]


def test_page_analysis_keeps_noncontiguous_targets_and_uses_previous_context(
    insight_platform,
) -> None:
    platform = insight_platform
    third_page_id = _import_insight_test_page(
        platform,
        chapter_id=str(platform["chapter"]["id"]),
        logical_path="page-3.png",
        color=(160, 170, 180),
        idempotency_key="noncontiguous-page-3",
    )
    fourth_page_id = _import_insight_test_page(
        platform,
        chapter_id=str(platform["chapter"]["id"]),
        logical_path="page-4.png",
        color=(150, 160, 170),
        idempotency_key="noncontiguous-page-4",
    )
    assert third_page_id != fourth_page_id

    InsightAnalysisCommandService(platform["engine"]).create_analysis_job(
        command={
            "bookId": str(platform["book"]["id"]),
            "scope": "page",
            "pageIds": [platform["page_ids"][0], fourth_page_id],
        },
        idempotency_key="noncontiguous-page-analysis",
    )
    algorithms = FakeInsightAlgorithms()
    assert _run_job(platform, algorithms) == "completed"
    assert algorithms.batches == [(1,), (4,)]
    assert algorithms.previous_batches == [(), ((1,),)]


def test_incremental_analysis_uses_prior_published_batches_as_initial_context(
    insight_platform,
) -> None:
    platform = insight_platform
    for index, color in enumerate(((145, 155, 165), (135, 145, 155)), 3):
        _import_insight_test_page(
            platform,
            chapter_id=str(platform["chapter"]["id"]),
            logical_path=f"incremental-context-{index}.png",
            color=color,
            idempotency_key=f"incremental-context-{index}",
        )
    with platform["engine"].begin() as connection:
        row = connection.execute(
            select(
                app_settings.c.payload_json,
                app_settings.c.revision,
            ).where(app_settings.c.domain == "insight")
        ).mappings().one()
        payload = json.loads(row["payload_json"])
        batch = payload.setdefault("analysis", {}).setdefault("batch", {})
        batch["layers"][0]["unitsPerGroup"] = 1
        batch["contextBatchCount"] = 2
        connection.execute(
            update(app_settings)
            .where(app_settings.c.domain == "insight")
            .values(
                payload_json=json.dumps(payload, separators=(",", ":")),
                revision=int(row["revision"]) + 1,
            )
        )

    InsightAnalysisCommandService(platform["engine"]).create_analysis_job(
        command={"bookId": str(platform["book"]["id"]), "scope": "full"},
        idempotency_key="incremental-context-baseline",
    )
    assert _run_job(platform, FakeInsightAlgorithms()) == "completed"

    with platform["engine"].connect() as connection:
        ordered_page_ids = [
            str(value)
            for value in connection.execute(
                select(pages.c.id)
                .where(pages.c.chapter_id == str(platform["chapter"]["id"]))
                .order_by(pages.c.ordinal)
            ).scalars()
        ]
    assert len(ordered_page_ids) == 4

    def replace_source(page_id: str, color: tuple[int, int, int]) -> None:
        replacement = BytesIO()
        with Image.new("RGB", (64, 64), color) as image:
            image.save(replacement, format="PNG")
        AssetStorageService(
            platform["data_root"],
            platform["engine"],
        ).publish_bytes(
            replacement.getvalue(),
            extension="png",
            mime_type="image/png",
            width=64,
            height=64,
            bind=lambda connection, asset_id: connection.execute(
                update(page_assets)
                .where(
                    page_assets.c.page_id == page_id,
                    page_assets.c.role == "source",
                )
                .values(asset_id=asset_id)
            ),
        )

    replace_source(ordered_page_ids[1], (20, 40, 60))
    replace_source(ordered_page_ids[3], (30, 50, 70))

    InsightAnalysisCommandService(platform["engine"]).create_analysis_job(
        command={
            "bookId": str(platform["book"]["id"]),
            "scope": "incremental",
        },
        idempotency_key="incremental-context-run",
    )
    algorithms = FakeInsightAlgorithms()
    assert _run_job(platform, algorithms) == "completed"
    assert algorithms.batches == [(2,), (4,)]
    assert algorithms.previous_batches == [((1,),), ((2,), (3,))]


@pytest.mark.parametrize("scope", ("page", "chapter", "incremental"))
@pytest.mark.parametrize("context_count", (0, 1))
def test_local_analysis_uses_book_context_without_future_pages(insight_platform, scope, context_count):
    platform = insight_platform
    book_id = platform["book"]["id"]
    chapter = ContentRepository(platform["engine"]).create_chapter(book_id=book_id, title="second")
    added = [
        _import_insight_test_page(platform, chapter_id=chapter["id"], logical_path=f"context-{i}.png",
                                 color=(i, 80, 90), idempotency_key=f"context-{i}")
        for i in (3, 4)
    ]
    commands = InsightAnalysisCommandService(platform["engine"])
    commands.create_analysis_job(command={"bookId": book_id, "scope": "full"}, idempotency_key="context-base")
    assert _run_job(platform, FakeInsightAlgorithms()) == "completed"
    with platform["engine"].begin() as connection:
        settings = json.loads(connection.execute(select(app_settings.c.payload_json).where(
            app_settings.c.domain == "insight",
        )).scalar_one())
        settings["analysis"]["batch"]["layers"][0]["unitsPerGroup"] = 5
        settings["analysis"]["batch"]["contextBatchCount"] = context_count
        connection.execute(update(app_settings).where(app_settings.c.domain == "insight")
                           .values(payload_json=json.dumps(settings)))
        if scope == "incremental":
            connection.execute(delete(analysis_heads).where(analysis_heads.c.page_id == added[0]))
    command = {"bookId": book_id, "scope": scope}
    if scope == "page":
        command["pageIds"] = [added[0]]
    elif scope == "chapter":
        command["chapterIds"] = [chapter["id"]]
    commands.create_analysis_job(command=command, idempotency_key=f"local-{scope}")
    algorithms = FakeInsightAlgorithms()
    assert _run_job(platform, algorithms) == "completed"
    assert algorithms.batches == ([(3, 4)] if scope == "chapter" else [(3,)])
    assert algorithms.previous_batches == ([((1, 2),)] if context_count else [()])


@pytest.mark.parametrize("reorder", (False, True))
def test_retry_includes_newly_analyzed_pages_in_current_book_order(insight_platform, reorder):
    platform = insight_platform
    book_id = platform["book"]["id"]
    commands = InsightAnalysisCommandService(platform["engine"])
    original = commands.create_analysis_job(command={"bookId": book_id, "scope": "full"}, idempotency_key="retry-base")
    assert _run_job(platform, FakeInsightAlgorithms(fail_page=2)) == "completed_with_errors"
    added = _import_insight_test_page(
        platform, chapter_id=platform["chapter"]["id"], logical_path="page-3.png",
        color=(110, 60, 80), idempotency_key="new-context",
    )
    commands.create_analysis_job(command={"bookId": book_id, "scope": "page", "pageIds": [added]},
                                 idempotency_key="analyze-added")
    assert _run_job(platform, FakeInsightAlgorithms()) == "completed"
    if reorder:
        content = ContentRepository(platform["engine"])
        chapter = content.list_chapters(book_id)["chapters"][0]
        content.reorder_pages(chapter_id=platform["chapter"]["id"],
                              ordered_ids=[added, *platform["page_ids"]],
                              base_revision=chapter["pageOrderRevision"])
    retry = JobRetryService(platform["engine"], profile=LOCAL_PROFILE).retry(
        job_id=original["jobIds"][0], failed_only=True, strategy="original", idempotency_key="retry-whole-book",
    )
    algorithms = FakeInsightAlgorithms()
    assert _run_job(platform, algorithms) == "completed"
    assert algorithms.calls == ([3] if reorder else [2])
    assert algorithms.previous_batches == ([((1, 2),)] if reorder else [((1,),)])
    snapshot = InsightDerivedRepository(platform["engine"]).snapshot(book_id=book_id)
    assert [page["pageNumber"] for page in snapshot.pages] == [1, 2, 3]
    assert InsightRepository(platform["engine"]).get_run(retry["runId"])["successCount"] == 3


def test_previous_context_excludes_analysis_for_replaced_sources(insight_platform):
    platform = insight_platform
    accepted = InsightAnalysisCommandService(platform["engine"]).create_analysis_job(
        command={"bookId": platform["book"]["id"], "scope": "full"}, idempotency_key="context-validity",
    )
    assert _run_job(platform, FakeInsightAlgorithms()) == "completed"
    with platform["engine"].begin() as connection:
        replacement = connection.execute(select(page_assets.c.asset_id).where(
            page_assets.c.page_id == platform["page_ids"][1], page_assets.c.role == "source",
        )).scalar_one()
        connection.execute(update(page_assets).where(
            page_assets.c.page_id == platform["page_ids"][0], page_assets.c.role == "source",
        ).values(asset_id=replacement))
    context = InsightRepository(platform["engine"]).previous_successful_batches(
        run_id=accepted["runId"], before_page_number=3, pages_per_batch=1,
        batch_count=2, grouping="global",
    )
    assert [[page["page_number_snapshot"] for page in batch] for batch in context] == [[2]]


def test_full_analysis_degraded_publish_keeps_failed_page_missing(
    insight_platform,
) -> None:
    platform = insight_platform
    accepted = InsightAnalysisCommandService(
        platform["engine"]
    ).create_analysis_job(
        command={
            "bookId": str(platform["book"]["id"]),
            "scope": "full",
        },
        idempotency_key="degraded-1",
    )
    assert (
        _run_job(platform, FakeInsightAlgorithms(fail_page=2))
        == "completed_with_errors"
    )
    run = InsightRepository(platform["engine"]).get_run(
        str(accepted["runId"])
    )
    assert run["status"] == "completed_with_errors"
    assert run["successCount"] == 1
    assert run["failedCount"] == 1
    assert run["missingPageIds"] == [platform["page_ids"][1]]
    page_one = InsightRepository(platform["engine"]).page_detail(
        page_id=platform["page_ids"][0]
    )
    page_two = InsightRepository(platform["engine"]).page_detail(
        page_id=platform["page_ids"][1]
    )
    assert page_one["analysisState"] == "ready"
    assert page_two["analysisState"] == "failed"
    assert InsightRepository(platform["engine"]).list_chapters(
        str(platform["book"]["id"])
    )["items"][0]["analysisCounts"] == {
        "ready": 1,
        "stale": 0,
        "running": 0,
        "failed": 1,
        "not_analyzed": 0,
    }
    bootstrap = InsightRepository(platform["engine"]).bootstrap()
    book = next(
        item
        for item in bootstrap["books"]
        if item["bookId"] == str(platform["book"]["id"])
    )
    assert book["pageCount"] == 2
    assert book["analyzedPageCount"] == 1
    assert book["activeRun"]["status"] == "completed_with_errors"


def test_failed_run_counts_all_unfinished_targets(insight_platform) -> None:
    platform = insight_platform
    accepted = InsightAnalysisCommandService(
        platform["engine"]
    ).create_analysis_job(
        command={
            "bookId": str(platform["book"]["id"]),
            "scope": "full",
        },
        idempotency_key="failed-before-targets-finish",
    )

    with platform["engine"].begin() as connection:
        InsightRepository.close_unpublished_run(
            connection,
            run_id=str(accepted["runId"]),
        )
        InsightRepository.close_unpublished_run(
            connection,
            run_id=str(accepted["runId"]),
        )

    run = InsightRepository(platform["engine"]).get_run(
        str(accepted["runId"])
    )
    assert run["status"] == "failed"
    assert run["successCount"] == 0
    assert run["failedCount"] == 2
    assert run["missingPageIds"] == platform["page_ids"]


def test_full_analysis_failed_item_retry_refreshes_settings_and_republishes(
    insight_platform,
) -> None:
    platform = insight_platform
    accepted = InsightAnalysisCommandService(
        platform["engine"]
    ).create_analysis_job(
        command={
            "bookId": str(platform["book"]["id"]),
            "scope": "full",
        },
        idempotency_key="retry-source",
    )
    assert (
        _run_job(platform, FakeInsightAlgorithms(fail_page=2))
        == "completed_with_errors"
    )

    with platform["engine"].begin() as connection:
        settings_row = connection.execute(
            select(
                app_settings.c.payload_json,
                app_settings.c.revision,
            ).where(app_settings.c.domain == "insight")
        ).mappings().one()
        payload = json.loads(settings_row["payload_json"])
        batch = payload.setdefault("analysis", {}).setdefault("batch", {})
        batch["layers"][0]["unitsPerGroup"] = 1
        batch["contextBatchCount"] = 1
        connection.execute(
            update(app_settings)
            .where(app_settings.c.domain == "insight")
            .values(
                payload_json=json.dumps(payload, separators=(",", ":")),
                revision=int(settings_row["revision"]) + 1,
            )
        )

    retried = JobRetryService(platform["engine"], profile=LOCAL_PROFILE).retry(
        job_id=str(accepted["jobIds"][0]),
        failed_only=True,
        strategy="current",
        idempotency_key="retry-current",
    )
    retry_job_id = str(retried["jobIds"][0])
    with platform["engine"].connect() as connection:
        config = json.loads(
            connection.execute(
                select(jobs.c.config_json).where(jobs.c.id == retry_job_id)
            ).scalar_one()
        )

    assert retried["retryMode"] == "current"
    assert config["runId"] == retried["runId"]
    assert retried["runId"] != accepted["runId"]
    assert config["analysis"]["pagesPerBatch"] == 1
    retry_detail = JobQueueRepository(platform["engine"]).get_job(
        retry_job_id
    )
    assert retry_detail["counts"]["total"] == 11
    assert retry_detail["target"]["pageCount"] == 1
    assert retry_detail["target"]["retryItemCount"] == 1
    retry_algorithms = FakeInsightAlgorithms()
    assert _run_job(platform, retry_algorithms) == "completed"
    assert retry_algorithms.batches == [(2,)]
    assert retry_algorithms.previous_batches == [((1,),)]

    run = InsightRepository(platform["engine"]).get_run(
        str(retried["runId"])
    )
    assert run["status"] == "completed"
    assert run["successCount"] == 2
    assert run["failedCount"] == 0
    assert run["missingPageIds"] == []


@pytest.mark.parametrize("strategy", ("current", "original"))
def test_partial_analysis_retry_creates_isolated_run_and_rebinds_source(
    insight_platform,
    strategy: str,
) -> None:
    platform = insight_platform
    page_id = str(platform["page_ids"][1])
    accepted = InsightAnalysisCommandService(
        platform["engine"]
    ).create_analysis_job(
        command={
            "bookId": str(platform["book"]["id"]),
            "scope": "page",
            "pageIds": [page_id],
        },
        idempotency_key=f"partial-retry-source-{strategy}",
    )
    assert (
        _run_job(platform, FakeInsightAlgorithms(fail_page=2))
        == "completed_with_errors"
    )

    with platform["engine"].connect() as connection:
        original_asset_id = str(
            connection.execute(
                select(page_assets.c.asset_id).where(
                    page_assets.c.page_id == page_id,
                    page_assets.c.role == "source",
                )
            ).scalar_one()
        )
    replacement = BytesIO()
    with Image.new("RGB", (64, 64), (12, 34, 56)) as image:
        image.save(replacement, format="PNG")
    replacement_asset = AssetStorageService(
        platform["data_root"],
        platform["engine"],
    ).publish_bytes(
        replacement.getvalue(),
        extension="png",
        mime_type="image/png",
        width=64,
        height=64,
        bind=lambda connection, asset_id: connection.execute(
            update(page_assets)
            .where(
                page_assets.c.page_id == page_id,
                page_assets.c.role == "source",
            )
            .values(asset_id=asset_id)
        ),
    )

    retried = JobRetryService(platform["engine"], profile=LOCAL_PROFILE).retry(
        job_id=str(accepted["jobIds"][0]),
        failed_only=True,
        strategy=strategy,
        idempotency_key=f"partial-retry-{strategy}",
    )
    retry_job_id = str(retried["jobIds"][0])
    expected_asset_id = replacement_asset.id
    with platform["engine"].connect() as connection:
        bound_asset_id = str(
            connection.execute(
                select(job_asset_inputs.c.asset_id).where(
                    job_asset_inputs.c.job_id == retry_job_id,
                    job_asset_inputs.c.role == "source",
                )
            ).scalar_one()
        )
        config = json.loads(
            connection.execute(
                select(jobs.c.config_json).where(jobs.c.id == retry_job_id)
            ).scalar_one()
        )

    assert retried["retryMode"] == strategy
    assert retried["runId"] != accepted["runId"]
    assert config["runId"] == retried["runId"]
    assert config["targetCount"] == 1
    assert bound_asset_id == expected_asset_id
    assert bound_asset_id != original_asset_id
    assert (
        JobQueueRepository(platform["engine"])
        .get_job(retry_job_id)["counts"]["total"]
        == 11
    )
    assert _run_job(platform, FakeInsightAlgorithms()) == "completed"

    run = InsightRepository(platform["engine"]).get_run(
        str(retried["runId"])
    )
    with platform["engine"].connect() as connection:
        result_asset_id = str(
            connection.execute(
                select(analysis_page_results.c.source_asset_id).where(
                    analysis_page_results.c.run_id == str(retried["runId"])
                )
            ).scalar_one()
        )
    assert run["status"] == "completed"
    assert run["successCount"] == 1
    assert result_asset_id == expected_asset_id


def test_page_summaries_include_source_assets_but_only_thumbnail_urls(
    insight_platform,
) -> None:
    repository = InsightRepository(insight_platform["engine"])
    result = repository.list_pages(
        book_id=str(insight_platform["book"]["id"]),
        chapter_id=None,
        after=0,
        limit=100,
    )

    assert [item["pageId"] for item in result["items"]] == (
        insight_platform["page_ids"]
    )
    assert all(item["sourceAssetId"] for item in result["items"])
    assert all(
        item["thumbnailUrl"].startswith("/api/v2/assets/")
        for item in result["items"]
    )
    assert all(
        item["sourceAssetId"] not in item["thumbnailUrl"]
        for item in result["items"]
    )


def test_page_scope_publishes_page_and_global_book_results(
    insight_platform,
) -> None:
    platform = insight_platform
    accepted = InsightAnalysisCommandService(
        platform["engine"]
    ).create_analysis_job(
        command={
            "bookId": str(platform["book"]["id"]),
            "scope": "page",
            "pageIds": [platform["page_ids"][1]],
        },
        idempotency_key="page-scope-1",
    )
    assert _run_job(platform, FakeInsightAlgorithms()) == "completed"
    with platform["engine"].connect() as connection:
        book_head = connection.execute(
            select(analysis_heads.c.id).where(
                analysis_heads.c.book_id == platform["book"]["id"],
                analysis_heads.c.page_id.is_(None),
            )
        ).scalar_one_or_none()
        page_head = connection.execute(
            select(analysis_heads.c.active_run_id).where(
                analysis_heads.c.page_id == platform["page_ids"][1]
            )
        ).scalar_one()
    assert book_head is not None
    assert page_head == accepted["runId"]


def test_page_state_distinguishes_local_reanalysis_from_full_run_fallback(
    insight_platform,
) -> None:
    platform = insight_platform
    book_id = str(platform["book"]["id"])
    page_id = platform["page_ids"][1]
    commands = InsightAnalysisCommandService(platform["engine"])
    repository = InsightRepository(platform["engine"])

    commands.create_analysis_job(
        command={"bookId": book_id, "scope": "full"},
        idempotency_key="page-state-full-baseline",
    )
    assert _run_job(platform, FakeInsightAlgorithms()) == "completed"

    commands.create_analysis_job(
        command={
            "bookId": book_id,
            "scope": "page",
            "pageIds": [page_id],
        },
        idempotency_key="page-state-local-reanalysis",
    )
    pending_detail = repository.page_detail(page_id=page_id)
    assert pending_detail["analysisState"] == "running"
    assert pending_detail["analysis"] is not None
    assert _run_job(platform, FakeInsightAlgorithms()) == "completed"
    local_detail = repository.page_detail(page_id=page_id)
    assert local_detail["analysisState"] == "ready"
    assert local_detail["staleReasons"] == []
    listed = repository.list_pages(
        book_id=book_id,
        chapter_id=None,
        after=0,
        limit=100,
    )
    assert listed["items"][1]["analysisState"] == "ready"
    assert repository.list_chapters(book_id)["items"][0][
        "analysisCounts"
    ] == {
        "ready": 2,
        "stale": 0,
        "running": 0,
        "failed": 0,
        "not_analyzed": 0,
    }
    commands.create_analysis_job(
        command={"bookId": book_id, "scope": "full"},
        idempotency_key="page-state-degraded-full",
    )
    assert (
        _run_job(platform, FakeInsightAlgorithms(fail_page=2))
        == "completed_with_errors"
    )
    fallback_detail = repository.page_detail(page_id=page_id)
    assert fallback_detail["analysisState"] == "stale"
    assert fallback_detail["staleReasons"] == [
        "fallback_from_previous_run"
    ]
    assert repository.list_chapters(book_id)["items"][0][
        "analysisCounts"
    ] == {
        "ready": 1,
        "stale": 1,
        "running": 0,
        "failed": 0,
        "not_analyzed": 0,
    }
    fallback_snapshot = InsightDerivedRepository(
        platform["engine"]
    ).snapshot(book_id=book_id)
    assert [page["pageId"] for page in fallback_snapshot.pages] == [
        platform["page_ids"][0]
    ]
    assert fallback_snapshot.source_run_status == "completed_with_errors"

    commands.create_analysis_job(
        command={
            "bookId": book_id,
            "scope": "page",
            "pageIds": [page_id],
        },
        idempotency_key="page-state-reanalysis-after-degraded-full",
    )
    assert _run_job(platform, FakeInsightAlgorithms()) == "completed"
    recovered_detail = repository.page_detail(page_id=page_id)
    assert recovered_detail["analysisState"] == "ready"
    assert recovered_detail["staleReasons"] == []
    assert repository.list_chapters(book_id)["items"][0][
        "analysisCounts"
    ] == {
        "ready": 2,
        "stale": 0,
        "running": 0,
        "failed": 0,
        "not_analyzed": 0,
    }
    recovered_snapshot = InsightDerivedRepository(
        platform["engine"]
    ).snapshot(book_id=book_id)
    assert set(recovered_snapshot.result_ids) == {
        item["activeAnalysisId"]
        for item in repository.list_pages(
            book_id=book_id,
            chapter_id=None,
            after=0,
            limit=100,
        )["items"]
    }
    assert recovered_snapshot.source_run_id is not None


def test_page_state_remains_running_until_the_run_is_published(
    insight_platform,
) -> None:
    platform = insight_platform
    accepted = InsightAnalysisCommandService(
        platform["engine"]
    ).create_analysis_job(
        command={
            "bookId": str(platform["book"]["id"]),
            "scope": "full",
        },
        idempotency_key="page-state-through-publication",
    )
    queue = JobQueueRepository(platform["engine"])
    worker = InsightAnalysisWorkerService(
        data_root=platform["data_root"],
        engine=platform["engine"],
        jobs=queue,
        algorithms=FakeInsightAlgorithms(),
    )
    fence = queue.claim_next(worker_epoch_id=platform["epoch_id"])
    assert fence is not None
    step = queue.next_step(fence)
    assert step is not None
    worker.handle(fence, step)
    with platform["engine"].connect() as connection:
        assert connection.execute(
            select(analysis_run_targets.c.status).where(
                analysis_run_targets.c.run_id == accepted["runId"],
                analysis_run_targets.c.page_id_snapshot
                == platform["page_ids"][0],
            )
        ).scalar_one() == "completed"
    listed = InsightRepository(platform["engine"]).list_pages(
        book_id=str(platform["book"]["id"]),
        chapter_id=None,
        after=0,
        limit=100,
    )
    assert listed["items"][0]["analysisState"] == "running"
    assert queue.request_cancel(str(accepted["jobIds"][0]))["status"] in {
        "cancelled",
    }


def test_page_reorder_marks_analysis_and_whole_book_derivatives_stale(
    insight_platform,
) -> None:
    platform = insight_platform
    book_id = str(platform["book"]["id"])
    commands = InsightAnalysisCommandService(platform["engine"])
    repository = InsightRepository(platform["engine"])
    content = ContentRepository(platform["engine"])
    commands.create_analysis_job(
        command={"bookId": book_id, "scope": "full"},
        idempotency_key="page-order-full-baseline",
    )
    assert _run_job(platform, FakeInsightAlgorithms()) == "completed"

    chapter = content.list_chapters(book_id)["chapters"][0]
    content.reorder_pages(
        chapter_id=str(chapter["id"]),
        ordered_ids=list(reversed(platform["page_ids"])),
        base_revision=int(chapter["pageOrderRevision"]),
    )

    detail = repository.page_detail(page_id=platform["page_ids"][0])
    assert detail["displayPageNumber"] == 2
    assert detail["analysis"]["page_number_snapshot"] == 1
    assert detail["analysisState"] == "stale"
    assert detail["staleReasons"] == ["page_order_changed"]
    listed = repository.list_pages(
        book_id=book_id,
        chapter_id=None,
        after=0,
        limit=100,
    )
    assert [item["analysisState"] for item in listed["items"]] == [
        "stale",
        "stale",
    ]
    assert repository.list_chapters(book_id)["items"][0][
        "analysisCounts"
    ] == {
        "ready": 0,
        "stale": 2,
        "running": 0,
        "failed": 0,
        "not_analyzed": 0,
    }
    snapshot = InsightDerivedRepository(platform["engine"]).snapshot(
        book_id=book_id
    )
    assert [page["pageId"] for page in snapshot.pages] == list(
        reversed(platform["page_ids"])
    )
    assert [page["pageNumber"] for page in snapshot.pages] == [1, 2]
    assert [
        page["analysis"]["page_number_snapshot"]
        for page in snapshot.pages
    ] == [2, 1]

    recent = repository.list_recent_page_analyses(book_id=book_id)
    assert {item["displayPageNumber"] for item in recent["items"]} == {1, 2}
    with platform["engine"].connect() as connection:
        assert set(
            connection.execute(
                select(analysis_artifacts.c.status).where(
                    analysis_artifacts.c.book_id == book_id,
                    analysis_artifacts.c.is_active.is_(True),
                )
            ).scalars()
        ) == {"stale"}
        assert connection.execute(
            select(timeline_versions.c.status).where(
                timeline_versions.c.book_id == book_id,
                timeline_versions.c.is_active.is_(True),
            )
        ).scalar_one() == "stale"
        assert connection.execute(
            select(vector_generations.c.status).where(
                vector_generations.c.book_id == book_id,
                vector_generations.c.is_active.is_(True),
            )
        ).scalar_one() == "stale"

    InsightDerivedCommandService(platform["engine"]).create_job(
        book_id=book_id,
        kind="overview",
        template="no_spoiler",
        idempotency_key="page-order-overview-rebuild",
    )
    assert (
        _run_derived_job(platform, algorithms=FakeDerivedAlgorithms())
        == "completed"
    )
    rebuilt_overview = InsightDerivedRepository(
        platform["engine"]
    ).get_artifact(
        book_id=book_id,
        kind="overview",
        template="no_spoiler",
    )
    assert rebuilt_overview is not None
    assert rebuilt_overview["status"] == "ready"


def test_source_replacement_marks_analysis_and_derivatives_stale(
    insight_platform,
) -> None:
    platform = insight_platform
    book_id = str(platform["book"]["id"])
    page_id = platform["page_ids"][0]
    commands = InsightAnalysisCommandService(platform["engine"])
    repository = InsightRepository(platform["engine"])
    content = ContentRepository(platform["engine"])
    commands.create_analysis_job(
        command={"bookId": book_id, "scope": "full"},
        idempotency_key="source-replacement-full-baseline",
    )
    assert _run_job(platform, FakeInsightAlgorithms()) == "completed"
    InsightDerivedCommandService(platform["engine"]).create_job(
        book_id=book_id,
        kind="overview",
        template="no_spoiler",
        idempotency_key="source-replacement-overview-history",
    )
    assert (
        _run_derived_job(platform, algorithms=FakeDerivedAlgorithms())
        == "completed"
    )
    with platform["engine"].connect() as connection:
        inactive_artifact_id = connection.execute(
            select(analysis_artifacts.c.id).where(
                analysis_artifacts.c.book_id == book_id,
                analysis_artifacts.c.kind == "overview",
                analysis_artifacts.c.template == "no_spoiler",
                analysis_artifacts.c.is_active.is_(False),
            )
        ).scalar_one()

    replacement = BytesIO()
    with Image.new("RGB", (64, 64), (12, 34, 56)) as image:
        image.save(replacement, format="PNG")
    ImageImportService(
        data_root=platform["data_root"],
        repository=content,
        storage=AssetStorageService(
            platform["data_root"],
            platform["engine"],
        ),
    ).replace_page_source(
        page_id=page_id,
        base_source_revision=int(
            content.get_page_summary(page_id)["sourceRevision"]
        ),
        upload=BytesIO(replacement.getvalue()),
        idempotency_key="source-replacement-stales-insight",
    )

    detail = repository.page_detail(page_id=page_id)
    assert detail["analysisState"] == "stale"
    assert detail["staleReasons"] == ["source_changed"]
    with platform["engine"].connect() as connection:
        assert connection.execute(
            select(analysis_artifacts.c.status).where(
                analysis_artifacts.c.id == inactive_artifact_id
            )
        ).scalar_one() == "ready"
        assert set(
            connection.execute(
                select(analysis_artifacts.c.status).where(
                    analysis_artifacts.c.book_id == book_id,
                    analysis_artifacts.c.is_active.is_(True),
                )
            ).scalars()
        ) == {"stale"}
        assert connection.execute(
            select(timeline_versions.c.status).where(
                timeline_versions.c.book_id == book_id,
                timeline_versions.c.is_active.is_(True),
            )
        ).scalar_one() == "stale"
        assert connection.execute(
            select(vector_generations.c.status).where(
                vector_generations.c.book_id == book_id,
                vector_generations.c.is_active.is_(True),
            )
        ).scalar_one() == "stale"


def test_derived_rebuild_uses_available_pages_and_reports_partial_coverage(
    insight_platform,
) -> None:
    platform = insight_platform
    book_id = str(platform["book"]["id"])
    analysis_commands = InsightAnalysisCommandService(platform["engine"])
    analysis_commands.create_analysis_job(
        command={"bookId": book_id, "scope": "full"},
        idempotency_key="new-page-derived-full-baseline",
    )
    assert _run_job(platform, FakeInsightAlgorithms()) == "completed"

    payload = BytesIO()
    with Image.new("RGB", (64, 64), (78, 90, 12)) as image:
        image.save(payload, format="PNG")
    imported, _ = ImageImportService(
        data_root=platform["data_root"],
        repository=ContentRepository(platform["engine"]),
        storage=AssetStorageService(
            platform["data_root"],
            platform["engine"],
        ),
    ).import_page(
        chapter_id=str(platform["chapter"]["id"]),
        logical_path="page-3.png",
        text_style=dict(DEFAULT_TEXT_STYLE),
        upload=BytesIO(payload.getvalue()),
        idempotency_key="new-page-derived-import",
    )
    new_page_id = str(imported["page"]["id"])

    InsightDerivedCommandService(platform["engine"]).create_job(
        book_id=book_id, kind="overview", template="no_spoiler",
        idempotency_key="new-page-derived-before-analysis",
    )
    assert _run_derived_job(platform, algorithms=FakeDerivedAlgorithms()) == "completed"
    partial = InsightDerivedRepository(platform["engine"]).get_artifact(
        book_id=book_id, kind="overview", template="no_spoiler",
    )
    assert partial["status"] == "degraded"

    analysis_commands.create_analysis_job(
        command={
            "bookId": book_id,
            "scope": "page",
            "pageIds": [new_page_id],
        },
        idempotency_key="new-page-derived-page-analysis",
    )
    assert _run_job(platform, FakeInsightAlgorithms()) == "completed"
    snapshot = InsightDerivedRepository(platform["engine"]).snapshot(
        book_id=book_id
    )
    assert [page["pageId"] for page in snapshot.pages] == [
        *platform["page_ids"],
        new_page_id,
    ]


def test_note_revision_and_citation_snapshots(insight_platform) -> None:
    platform = insight_platform
    repository = InsightRepository(platform["engine"])
    note = repository.create_note(
        idempotency_key="note-revision-create",
        book_id=str(platform["book"]["id"]),
        title="线索",
        content="内容",
        citations=[{"pageId": platform["page_ids"][1]}],
    )
    assert note["revision"] == 1
    assert note["citations"][0]["pageNumberSnapshot"] == 2
    updated = repository.update_note(
        idempotency_key="note-revision-update",
        note_id=str(note["noteId"]),
        base_revision=1,
        title="线索（更新）",
        content="新内容",
        citations=[{"pageId": platform["page_ids"][0]}],
    )
    assert updated["revision"] == 2
    with pytest.raises(InsightConflict, match="笔记已在其他窗口更新"):
        repository.update_note(
            idempotency_key="note-revision-stale-update",
            note_id=str(note["noteId"]),
            base_revision=1,
            title="过期写入",
            content="",
            citations=[],
        )
    page = repository.list_notes(
        book_id=str(platform["book"]["id"]),
        limit=1,
    )
    assert page["items"][0]["content"] is None
    detail_page = repository.list_notes(
        book_id=str(platform["book"]["id"]),
        limit=1,
        include_content=True,
    )
    assert detail_page["items"][0]["content"] == "新内容"
    assert repository.get_note(note_id=note["noteId"])["content"] == "新内容"


def test_note_mutations_replay_idempotently(insight_platform) -> None:
    platform = insight_platform
    repository = InsightRepository(platform["engine"])
    book_id = str(platform["book"]["id"])
    create_input = {
        "idempotency_key": "note-idempotent-create",
        "book_id": book_id,
        "title": "幂等笔记",
        "content": "初始内容",
    }
    created = repository.create_note(**create_input)
    assert repository.create_note(**create_input) == created
    assert len(repository.list_notes(book_id=book_id)["items"]) == 1
    with pytest.raises(InsightConflict, match="Idempotency-Key"):
        repository.create_note(
            **{**create_input, "title": "不同内容"}
        )

    update_input = {
        "idempotency_key": "note-idempotent-update",
        "note_id": str(created["noteId"]),
        "base_revision": 1,
        "title": "幂等笔记",
        "content": "更新内容",
    }
    updated = repository.update_note(**update_input)
    assert repository.update_note(**update_input) == updated
    assert repository.get_note(note_id=str(created["noteId"]))["revision"] == 2

    delete_input = {
        "idempotency_key": "note-idempotent-delete",
        "note_id": str(created["noteId"]),
        "base_revision": 2,
    }
    repository.delete_note(**delete_input)
    repository.delete_note(**delete_input)
    with pytest.raises(InsightConflict, match="Idempotency-Key"):
        repository.delete_note(
            **{**delete_input, "base_revision": 3}
        )


@pytest.mark.parametrize("cursor", ("*", "不是-base64"))
def test_note_list_rejects_malformed_cursor(
    insight_platform,
    cursor: str,
) -> None:
    with pytest.raises(ValueError, match="invalid note cursor"):
        InsightRepository(insight_platform["engine"]).list_notes(
            book_id=str(insight_platform["book"]["id"]),
            cursor=cursor,
        )


def test_note_list_rejects_noncanonical_cursor(insight_platform) -> None:
    padded = base64.urlsafe_b64encode(
        b"2026-08-11T12:00:00|00000000-0000-0000-0000-000000000001"
    ).decode("ascii")
    assert padded.endswith("=")
    with pytest.raises(ValueError, match="invalid note cursor"):
        InsightRepository(insight_platform["engine"]).list_notes(
            book_id=str(insight_platform["book"]["id"]),
            cursor=padded,
        )


def test_note_citations_use_bulk_queries(insight_platform) -> None:
    platform = insight_platform
    repository = InsightRepository(platform["engine"])
    create_statements: list[str] = []

    def record_create_statement(
        _connection,
        _cursor,
        statement: str,
        _parameters,
        _context,
        _executemany,
    ) -> None:
        create_statements.append(statement.upper())

    event.listen(
        platform["engine"],
        "before_cursor_execute",
        record_create_statement,
    )
    try:
        repository.create_note(
            idempotency_key="note-bulk-citations-create",
            book_id=str(platform["book"]["id"]),
            title="批量引用",
            content="内容",
            citations=[
                {"pageId": page_id} for page_id in platform["page_ids"]
            ],
        )
    finally:
        event.remove(
            platform["engine"],
            "before_cursor_execute",
            record_create_statement,
        )
    assert sum(
        "FROM ANALYSIS_HEADS" in statement
        for statement in create_statements
    ) == 1

    repository.create_note(
        idempotency_key="note-bulk-citations-second",
        book_id=str(platform["book"]["id"]),
        title="第二条",
        content="内容",
        citations=[{"pageId": platform["page_ids"][0]}],
    )
    list_statements: list[str] = []

    def record_list_statement(
        _connection,
        _cursor,
        statement: str,
        _parameters,
        _context,
        _executemany,
    ) -> None:
        list_statements.append(statement.upper())

    event.listen(
        platform["engine"],
        "before_cursor_execute",
        record_list_statement,
    )
    try:
        listed = repository.list_notes(
            book_id=str(platform["book"]["id"]),
            limit=10,
        )
    finally:
        event.remove(
            platform["engine"],
            "before_cursor_execute",
            record_list_statement,
        )

    assert len(listed["items"]) == 2
    assert sum(
        "FROM NOTE_CITATIONS" in statement
        for statement in list_statements
    ) == 1


def test_insight_bootstrap_identifies_active_job_kinds(
    insight_platform,
) -> None:
    platform = insight_platform
    InsightAnalysisCommandService(platform["engine"]).create_analysis_job(
        command={
            "bookId": str(platform["book"]["id"]),
            "scope": "full",
        },
        idempotency_key="bootstrap-derived-source",
    )
    assert _run_job(platform, FakeInsightAlgorithms()) == "completed"
    accepted = InsightDerivedCommandService(platform["engine"]).create_job(
        book_id=str(platform["book"]["id"]),
        kind="timeline",
        template="default",
        idempotency_key="bootstrap-derived-kind",
    )

    active = next(
        item
        for item in InsightRepository(platform["engine"]).bootstrap()["activeJobs"]
        if item["jobId"] == accepted["jobIds"][0]
    )

    assert active["kind"] == "derived_rebuild"


def test_derived_artifacts_timeline_and_vectors_publish_as_generations(
    insight_platform,
) -> None:
    platform = insight_platform
    InsightAnalysisCommandService(platform["engine"]).create_analysis_job(
        command={
            "bookId": str(platform["book"]["id"]),
            "scope": "full",
        },
        idempotency_key="derived-source",
    )
    assert _run_job(platform, FakeInsightAlgorithms()) == "completed"
    commands = InsightDerivedCommandService(platform["engine"])
    repository = InsightDerivedRepository(platform["engine"])

    commands.create_job(
        book_id=str(platform["book"]["id"]),
        kind="overview",
        template="no_spoiler",
        idempotency_key="overview-1",
    )
    assert (
        _run_derived_job(platform, algorithms=FakeDerivedAlgorithms())
        == "completed"
    )
    overview = repository.get_artifact(
        book_id=str(platform["book"]["id"]),
        kind="overview",
        template="no_spoiler",
    )
    assert overview is not None
    assert overview["status"] == "ready"
    assert overview["payload"]["content"] == repository.book_context(repository.snapshot(book_id=platform["book"]["id"]))["content"]
    assert InsightRepository(platform["engine"]).list_overview_templates(
        str(platform["book"]["id"])
    ) == {"items": ["no_spoiler", "story_summary"]}
    recent_pages = InsightRepository(
        platform["engine"]
    ).list_recent_page_analyses(
        book_id=str(platform["book"]["id"]),
        limit=5,
    )
    assert len(recent_pages["items"]) == 2
    assert {
        item["displayPageNumber"] for item in recent_pages["items"]
    } == {1, 2}
    assert all(item["summary"] for item in recent_pages["items"])

    commands.create_job(
        book_id=str(platform["book"]["id"]),
        kind="timeline",
        template="default",
        idempotency_key="timeline-1",
    )
    assert (
        _run_derived_job(platform, algorithms=FakeDerivedAlgorithms())
        == "completed"
    )
    timeline = repository.get_timeline(
        book_id=str(platform["book"]["id"])
    )
    assert timeline is not None
    assert timeline["mode"] == "enhanced"
    assert timeline["events"][0]["summary"] == "event"
    assert timeline["characters"][0]["name"] == "Saber"
    assert timeline["pageThumbnails"]["1"].startswith("/api/v2/assets/")
    assert repository.list_timeline_characters(
        book_id=timeline["bookId"], fingerprint=timeline["dependencyFingerprint"],
    )["characters"] == timeline["characters"]
    assert repository.list_timeline_characters(book_id=timeline["bookId"], fingerprint="0" * 64) is None

    global_status = repository.qa_status(
        book_id=str(platform["book"]["id"]),
        mode="global",
    )
    assert global_status == {
        "available": True,
        "reason": None,
    }
    with platform["engine"].begin() as connection:
        connection.execute(
            update(analysis_artifacts)
            .where(
                analysis_artifacts.c.book_id == str(platform["book"]["id"]),
                analysis_artifacts.c.kind == "compressed_context",
                analysis_artifacts.c.template == "default",
                analysis_artifacts.c.is_active.is_(True),
            )
            .values(status="stale")
        )
    assert repository.qa_status(
        book_id=str(platform["book"]["id"]),
        mode="global",
    ) == {
        "available": True,
        "reason": None,
    }
    commands.create_job(
        book_id=str(platform["book"]["id"]),
        kind="compressed_context",
        template="default",
        idempotency_key="compressed-context-1",
    )
    assert (
        _run_derived_job(platform, algorithms=FakeDerivedAlgorithms())
        == "completed"
    )
    assert repository.qa_status(
        book_id=str(platform["book"]["id"]),
        mode="global",
    ) == {
        "available": True,
        "reason": None,
    }

    vector_store = FakeVectorStore()
    commands.create_job(
        book_id=str(platform["book"]["id"]),
        kind="vector",
        template="default",
        idempotency_key="vector-1",
    )
    assert (
        _run_derived_job(
            platform,
            algorithms=FakeDerivedAlgorithms(),
            vector_store=vector_store,
        )
        == "completed"
    )
    assert len(vector_store.publications) == 1
    status = repository.qa_status(book_id=str(platform["book"]["id"]))
    assert status["available"]
    assert status["coverage"] == {"pages": 2, "events": 2}
    with platform["engine"].connect() as connection:
        configs = [json.loads(row) for row in connection.scalars(select(jobs.c.config_json))]
    roles = {"vlm", "chat", "embedding", "reranker", "imageGen", "imageEdit"}
    assert {c.get("derivedKind", "analysis"): roles.intersection(c) for c in configs} == {
        "analysis": {"vlm", "chat", "embedding"},
        "overview": {"chat"}, "timeline": {"chat"}, "compressed_context": set(), "vector": {"embedding"},
    }


def test_vector_rebuild_accepts_saved_text_events_without_reanalyzing_pages(
    insight_platform,
) -> None:
    platform = insight_platform
    book_id = str(platform["book"]["id"])
    InsightAnalysisCommandService(platform["engine"]).create_analysis_job(
        command={"bookId": book_id, "scope": "full"},
        idempotency_key="legacy-layer-source",
    )
    assert _run_job(platform, FakeInsightAlgorithms()) == "completed"
    with platform["engine"].begin() as connection:
        page_results = list(connection.execute(select(analysis_page_results.c.id)).scalars())
        layers = list(connection.execute(select(analysis_layer_results).where(
            analysis_layer_results.c.layer_index == 0,
        )).mappings())
        assert layers
        for layer in layers:
            content = json.loads(layer["content_json"])
            content["key_events"][0] = "  旧格式事件：发现红书  "
            connection.execute(update(analysis_layer_results).where(
                analysis_layer_results.c.id == layer["id"],
            ).values(content_json=json.dumps(content, ensure_ascii=False)))

    InsightDerivedCommandService(platform["engine"]).create_job(
        book_id=book_id, kind="vector", template="default",
        idempotency_key="legacy-layer-vector-rebuild",
    )
    store = FakeVectorStore()
    assert _run_derived_job(platform, algorithms=FakeDerivedAlgorithms(), vector_store=store) == "completed"
    records = store.publications[0]["event_records"]
    old_events = [record for record in records if record["document"] == "旧格式事件：发现红书"]
    assert len(old_events) == len(layers)
    assert all(record["metadata"]["importance"] == "normal" for record in old_events)
    assert InsightDerivedRepository(platform["engine"]).qa_status(book_id=book_id)["available"]
    with platform["engine"].connect() as connection:
        assert list(connection.execute(select(analysis_page_results.c.id)).scalars()) == page_results


def test_local_reanalysis_does_not_reuse_older_full_run_derived_inputs(
    insight_platform,
) -> None:
    platform = insight_platform
    book_id = str(platform["book"]["id"])
    commands = InsightAnalysisCommandService(platform["engine"])
    commands.create_analysis_job(
        command={"bookId": book_id, "scope": "full"},
        idempotency_key="derived-current-full",
    )
    assert _run_job(platform, FakeInsightAlgorithms()) == "completed"

    repository = InsightDerivedRepository(platform["engine"])
    full_snapshot = repository.snapshot(book_id=book_id)
    assert full_snapshot.source_run_id is not None
    assert repository.book_context(full_snapshot)["content"]

    commands.create_analysis_job(
        command={
            "bookId": book_id,
            "scope": "page",
            "pageIds": [platform["page_ids"][0]],
        },
        idempotency_key="derived-current-local",
    )
    assert _run_job(platform, FakeInsightAlgorithms()) == "completed"

    current = repository.snapshot(book_id=book_id)
    assert current.source_run_id is not None
    assert current.source_run_id != full_snapshot.source_run_id
    assert current.source_run_status == "completed"
    assert repository.book_context(current)["content"]
    assert repository.book_context(current)["pageCount"] == len(current.pages)


def test_qa_status_does_not_report_corrupt_analysis_as_missing(
    insight_platform,
) -> None:
    platform = insight_platform
    book_id = str(platform["book"]["id"])
    InsightAnalysisCommandService(platform["engine"]).create_analysis_job(
        command={"bookId": book_id, "scope": "full"},
        idempotency_key="qa-corrupt-analysis",
    )
    assert _run_job(platform, FakeInsightAlgorithms()) == "completed"
    with platform["engine"].begin() as connection:
        active_result_id = connection.execute(
            select(analysis_heads.c.active_result_id).where(
                analysis_heads.c.book_id == book_id,
                analysis_heads.c.page_id == platform["page_ids"][0],
            )
        ).scalar_one()
        connection.execute(
            update(analysis_page_results)
            .where(analysis_page_results.c.id == active_result_id)
            .values(payload_json="[]")
        )

    with pytest.raises(InsightConflict, match="must be an object"):
        InsightDerivedRepository(platform["engine"]).qa_status(book_id=book_id)


@pytest.mark.parametrize(
    ("kind", "template"),
    [
        ("overview", "legacy_template"),
        ("timeline", "no_spoiler"),
        ("vector", "story_summary"),
        ("compressed_context", "story_summary"),
    ],
)
def test_derived_commands_reject_noncanonical_templates(
    insight_platform,
    kind,
    template,
) -> None:
    platform = insight_platform
    with pytest.raises(ValueError, match="template"):
        InsightDerivedCommandService(platform["engine"]).create_job(
            book_id=str(platform["book"]["id"]),
            kind=kind,
            template=template,
            idempotency_key=f"invalid-template-{kind}",
        )


@pytest.mark.parametrize("event_total", [2, 0, 2049])
def test_vector_progress_reports_committed_batches(
    insight_platform, caplog, monkeypatch, event_total,
) -> None:
    platform = insight_platform
    InsightAnalysisCommandService(platform["engine"]).create_analysis_job(
        command={"bookId": str(platform["book"]["id"]), "scope": "full"},
        idempotency_key="vector-progress-analysis",
    )
    assert _run_job(platform, FakeInsightAlgorithms()) == "completed"
    accepted = InsightDerivedCommandService(platform["engine"]).create_job(
        book_id=str(platform["book"]["id"]), kind="vector", template="default",
        idempotency_key="vector-progress",
    )
    if event_total != 2:
        monkeypatch.setattr(
            InsightDerivedWorkerService, "_layer_zero_event_records",
            lambda *_: [
                {"id": f"event-{index}", "document": f"事件 {index}", "metadata": {}}
                for index in range(event_total)
            ],
        )
    caplog.clear()
    caplog.set_level("INFO", logger="saber.user")
    assert _run_derived_job(
        platform, algorithms=FakeDerivedAlgorithms(),
        vector_store=CheckpointingFakeVectorStore(
            queue=JobQueueRepository(platform["engine"]),
            job_id=str(accepted["jobIds"][0]),
        ),
    ) == "completed"
    messages = [record.getMessage() for record in caplog.records]
    progress = [message for message in messages if "语义索引生成进度 [" in message]
    if event_total == 2049:
        assert "0/2051（0%）" in progress[0]
        assert "2050/2051（99%）" in progress[-2]
        assert "2051/2051（100%）" in progress[-1]
        assert all("100%" not in message for message in progress[:-1])
    else:
        expected = ["0/4（0%）", "2/4（50%）", "4/4（100%）"] if event_total else [
            "0/2（0%）", "2/2（100%）",
        ]
        assert len(progress) == len(expected)
        assert all(count in message for count, message in zip(expected, progress))
    assert all("\r" not in message for message in progress)
    completion = next(message for message in messages if "语义索引生成完成" in message)
    assert messages.index(completion) > messages.index(progress[-1])


def test_vector_cancel_fences_partial_generation_publication(
    insight_platform,
    caplog,
) -> None:
    platform = insight_platform
    InsightAnalysisCommandService(platform["engine"]).create_analysis_job(
        command={"bookId": str(platform["book"]["id"]), "scope": "full"},
        idempotency_key="vector-cancel-analysis",
    )
    assert _run_job(platform, FakeInsightAlgorithms()) == "completed"
    accepted = InsightDerivedCommandService(platform["engine"]).create_job(
        book_id=str(platform["book"]["id"]),
        kind="vector",
        template="default",
        idempotency_key="vector-cancel-safe-point",
    )
    job_id = str(accepted["jobIds"][0])
    queue = JobQueueRepository(platform["engine"])
    fence = queue.claim_next(worker_epoch_id=platform["epoch_id"])
    if fence is None:
        fence = queue.claim_next(worker_epoch_id=platform["epoch_id"])
    assert fence is not None
    step = queue.next_step(fence)
    assert step is not None
    service = InsightDerivedWorkerService(
        data_root=platform["data_root"],
        engine=platform["engine"],
        jobs=queue,
        algorithms=FakeDerivedAlgorithms(),
        vector_store=CheckpointingFakeVectorStore(
            queue=queue,
            job_id=job_id,
            control="cancel",
        ),
    )

    caplog.clear()
    caplog.set_level("INFO", logger="saber.user")
    with pytest.raises(AttemptFenced):
        service.handle(fence, step)

    messages = [record.getMessage() for record in caplog.records]
    assert any("0/4（0%）" in message for message in messages)
    assert not any("语义索引生成完成" in message for message in messages)
    detail = queue.get_job(job_id)
    assert detail["status"] == "cancelled"
    with platform["engine"].connect() as connection:
        generations = list(
            connection.execute(
                select(vector_generations)
                .where(vector_generations.c.book_id == platform["book"]["id"])
                .order_by(vector_generations.c.generation)
            ).mappings()
        )
    assert len(generations) == 1
    assert generations[0]["is_active"]


@pytest.mark.parametrize("pause_after_all_batches", [True, False])
def test_vector_pause_resumes_from_checkpoint_and_switches_only_on_completion(
    insight_platform,
    caplog,
    monkeypatch,
    pause_after_all_batches,
) -> None:
    platform = insight_platform
    InsightAnalysisCommandService(platform["engine"]).create_analysis_job(
        command={"bookId": str(platform["book"]["id"]), "scope": "full"},
        idempotency_key="vector-pause-analysis",
    )
    assert _run_job(platform, FakeInsightAlgorithms()) == "completed"
    accepted = InsightDerivedCommandService(platform["engine"]).create_job(
        book_id=str(platform["book"]["id"]),
        kind="vector",
        template="default",
        idempotency_key="vector-pause-safe-point",
    )
    job_id = str(accepted["jobIds"][0])
    queue = JobQueueRepository(platform["engine"])
    fence = queue.claim_next(worker_epoch_id=platform["epoch_id"])
    if fence is None:
        fence = queue.claim_next(worker_epoch_id=platform["epoch_id"])
    assert fence is not None
    step = queue.next_step(fence)
    assert step is not None
    paused_store = CheckpointingFakeVectorStore(
        queue=queue,
        job_id=job_id,
        control="pause" if pause_after_all_batches else None,
        control_after_batches=True,
    )
    if not pause_after_all_batches:
        publish_batches = paused_store.publish_batches

        def pause_after_pages(**kwargs):
            checkpoint = kwargs["on_batch"]

            def on_batch(kind, count):
                checkpoint(kind, count)
                if kind == "pages":
                    queue.request_pause(job_id)

            return publish_batches(**{**kwargs, "on_batch": on_batch})

        monkeypatch.setattr(paused_store, "publish_batches", pause_after_pages)
    service = InsightDerivedWorkerService(
        data_root=platform["data_root"],
        engine=platform["engine"],
        jobs=queue,
        algorithms=FakeDerivedAlgorithms(),
        vector_store=paused_store,
    )
    caplog.clear()
    caplog.set_level("INFO", logger="saber.user")
    with pytest.raises(AttemptFenced):
        service.handle(fence, step)
    assert queue.get_job(job_id)["status"] == "paused"
    assert not any("语义索引生成完成" in record.getMessage() for record in caplog.records)

    queue.resume(job_id)
    resumed_fence = queue.claim_next(worker_epoch_id=platform["epoch_id"])
    if resumed_fence is None:
        resumed_fence = queue.claim_next(worker_epoch_id=platform["epoch_id"])
    assert resumed_fence is not None
    resumed_step = queue.next_step(resumed_fence)
    assert resumed_step is not None
    assert resumed_step["checkpoint"]["pageCount"] == 2
    assert resumed_step["checkpoint"]["eventCount"] == (2 if pause_after_all_batches else 0)
    resumed_store = CheckpointingFakeVectorStore(
        queue=queue,
        job_id=job_id,
    )
    resumed_service = InsightDerivedWorkerService(
        data_root=platform["data_root"],
        engine=platform["engine"],
        jobs=queue,
        algorithms=FakeDerivedAlgorithms(),
        vector_store=resumed_store,
    )

    caplog.clear()
    resumed_service.handle(resumed_fence, resumed_step)
    progress = [
        record.getMessage() for record in caplog.records
        if "语义索引生成进度 [" in record.getMessage()
    ]
    expected = ["4/4（100%）"] if pause_after_all_batches else [
        "2/4（50%）", "4/4（100%）",
    ]
    assert len(progress) == len(expected)
    assert all(count in message for count, message in zip(expected, progress))

    assert queue.finish_if_complete(resumed_fence) == "completed"
    assert resumed_store.calls == [
        {
            "resume": True,
            "initialPageCount": 2,
            "initialEventCount": 2 if pause_after_all_batches else 0,
        }
    ]
    with platform["engine"].connect() as connection:
        active = connection.execute(
            select(vector_generations).where(
                vector_generations.c.book_id == platform["book"]["id"],
                vector_generations.c.is_active.is_(True),
            )
        ).mappings().one()
    assert active["generation"] == 2
    assert active["status"] == "ready"
    assert active["page_count"] == 2
    assert active["event_count"] == 2


def test_provider_timeline_falls_back_to_the_same_book_guide(
    monkeypatch,
) -> None:
    algorithms = ProviderDerivedAlgorithms()
    calls = iter(
        [
            ValueError("enhanced output was invalid"),
            {
                "content": {"story_summary": "压缩时间线"},
                "events": [{"summary": "事件", "page_numbers": [1]}],
                "characters": [],
            },
        ]
    )

    def fake_chat_json(*_args, **kwargs):
        result = next(calls)
        if isinstance(result, Exception):
            raise result
        return kwargs["validator"](result)

    monkeypatch.setattr(algorithms, "_chat_json", fake_chat_json)
    result = algorithms.build_timeline(
        [{"pageId": "page-1", "pageNumber": 1, "analysis": {"key_events": []}}],
        context="【剧情导读】事件\n【逐页资料】第1页 事件", config={},
    )

    assert result["mode"] == "compressed"
    assert result["content"] == {
        "story_summary": "压缩时间线",
        "requested_mode": "enhanced",
        "actual_mode": "compressed",
        "fallback_reason": "enhanced output was invalid",
        "degraded": True,
    }


@pytest.mark.parametrize("mode", ["enhanced", "compressed"])
@pytest.mark.parametrize("missing_field", ["name", "type", "status"])
def test_timeline_retries_incomplete_threads_before_publication(
    insight_platform, monkeypatch, mode, missing_field,
) -> None:
    platform = insight_platform
    book_id = str(platform["book"]["id"])
    InsightAnalysisCommandService(platform["engine"]).create_analysis_job(
        command={"bookId": book_id, "scope": "full"},
        idempotency_key="timeline-retry-source",
    )
    assert _run_job(platform, FakeInsightAlgorithms()) == "completed"
    repository = InsightDerivedRepository(platform["engine"])
    frozen = repository.snapshot(book_id=book_id)
    page_id = frozen.pages[0]["pageId"]
    response = {
        "content": {
            "story_summary": "发现红书，决定归还。",
            "plot_threads": [{"id": "return-book", "name": "归还红书", "type": "线索", "status": "未解决"}],
        },
        "events": [{"summary": "决定归还红书", "page_ids": [page_id]}],
        "characters": [],
    }
    broken = deepcopy(response)
    del broken["content"]["plot_threads"][0][missing_field]
    prompts = []
    expected_attempts = 2 if mode == "enhanced" else 4

    async def complete(_self, request, **_kwargs):
        prompts.append(request.messages[-1]["content"])
        return json.dumps(response if len(prompts) == expected_attempts else broken)

    async def immediate_sleep(_seconds):
        pass

    monkeypatch.setattr("src.shared.ai_transport.AsyncOpenAICompatibleTransport.complete", complete)
    monkeypatch.setattr("src.shared.openai_execution.asyncio.sleep", immediate_sleep)
    config = SettingsResolver(platform["engine"]).resolve_insight(book_id=book_id, scope="full")
    config["chat"]["openai_options"]["execution"]["business_retries"] = 1
    result = ProviderDerivedAlgorithms().build_timeline(
        [{"pageId": page_id, "pageNumber": 1, "analysis": {
            "key_events": [{"summary": "决定归还红书", "importance": "normal"}],
        }}], context="【剧情导读】发现红书，决定归还。\n【逐页资料】第1页 发现红书",
        config=config,
    )
    assert len(prompts) == expected_attempts
    assert result["mode"] == mode
    assert result["content"]["plot_threads"] == response["content"]["plot_threads"]
    assert all('"type":"伏笔","status":"未解决"' in prompt for prompt in prompts)
    if mode == "compressed":
        assert "全书导读生成漫画时间线" in prompts[-1]
    with platform["engine"].begin() as connection:
        repository.publish_timeline(connection=connection, frozen=frozen, result=result)
    timeline = repository.get_timeline(book_id=book_id)
    assert timeline["mode"] == mode
    assert timeline["content"]["plot_threads"] == response["content"]["plot_threads"]


def test_timeline_invalid_metadata_falls_back_to_page_events(monkeypatch) -> None:
    algorithms = ProviderDerivedAlgorithms()
    responses = iter([
        {"story_summary": "摘要", "plot_threads": [{"id": "thread", "description": "缺少必填字段"}]},
        {"story_summary": " ", "plot_threads": []},
    ])
    calls = []

    def fake_chat_json(prompt, **kwargs):
        calls.append(prompt)
        return kwargs["validator"]({
            "content": next(responses),
            "events": [{"summary": "发现红书", "page_ids": ["page-1"]}],
            "characters": [],
        })

    monkeypatch.setattr(algorithms, "_chat_json", fake_chat_json)
    result = algorithms.build_timeline(
        [{"pageId": "page-1", "pageNumber": 1, "analysis": {
            "key_events": [{"summary": "发现红书", "importance": "normal"}],
        }}], context="【剧情导读】发现红书\n【逐页资料】第1页 发现红书", config={},
    )
    assert len(calls) == 2
    assert result["mode"] == "simple"
    assert result["content"]["degraded"] is True
    assert "name must be a non-empty string" in result["content"]["fallback_reason"]
    assert "story_summary must be a non-empty string" in result["content"]["fallback_reason"]
    assert result["events"] == [{
        "summary": "发现红书", "importance": "normal", "page_ids": ["page-1"], "page_numbers": [1],
    }]


@pytest.mark.parametrize("template", ("no_spoiler", "story_summary"))
def test_overview_prompt_example_matches_persisted_artifact_contract(monkeypatch, template):
    algorithms = ProviderDerivedAlgorithms()

    def chat_json(prompt, **kwargs):
        start = prompt.index('{"title":')
        example, _ = json.JSONDecoder().raw_decode(prompt[start:])
        assert set(example) == {"title", "content"}
        assert all(isinstance(value, str) and value.strip() for value in example.values())
        return kwargs["validator"](example)

    monkeypatch.setattr(algorithms, "_chat_json", chat_json)
    result = algorithms.build_overview(
        "第1页 发现红书",
        template=template, config={},
    )
    assert isinstance(result["content"], str)


def test_provider_layer_normalizes_text_and_object_events_before_saving(monkeypatch) -> None:
    algorithms = ProviderDerivedAlgorithms()
    response = {"summary": " 本组摘要 ", "key_events": [
        " 发现红书 ",
        {"summary": " 归还书本 ", "importance": "high", "event_type": " action "},
        {"summary": "后续事件"},
    ]}
    monkeypatch.setattr(algorithms, "_chat_json", lambda *_args, **kwargs: kwargs["validator"](response))
    result = algorithms.build_layer([], layer={"name": "汇总", "promptType": "segment_summary"}, config={})
    assert result == {"summary": "本组摘要", "key_events": [
        {"summary": "发现红书", "importance": "normal"},
        {"summary": "归还书本", "importance": "high", "event_type": "action"},
        {"summary": "后续事件", "importance": "normal"},
    ]}
    assert response["key_events"][0] == " 发现红书 "


@pytest.mark.parametrize("events", [
    None, {}, [None], [12], [" "], [{}],
    [{"summary": "事件", "importance": "unexpected"}],
    [{"summary": "事件", "importance": []}],
    [{"summary": "事件", "event_type": ""}],
])
def test_provider_layer_rejects_invalid_events_in_model_response(monkeypatch, events) -> None:
    algorithms = ProviderDerivedAlgorithms()
    monkeypatch.setattr(algorithms, "_chat_json", lambda *_args, **kwargs: kwargs["validator"](
        {"summary": "摘要", "key_events": events},
    ))
    with pytest.raises(ValueError, match="summary layer key_events"):
        algorithms.build_layer([], layer={"name": "汇总", "promptType": "segment_summary"}, config={})


@pytest.mark.parametrize(
    ("method_name", "result", "message"),
    [
        ("build_layer", {}, "non-empty object"),
        ("build_layer", {"summary": " ", "key_events": ["事件"]}, "summary must be non-empty text"),
        ("build_overview", {}, "non-empty object"),
        ("build_overview", {"title": "title", "content": ""}, "content must be a non-empty string"),
    ],
)
def test_provider_derived_algorithms_reject_empty_or_partial_results(
    monkeypatch,
    method_name,
    result,
    message,
) -> None:
    algorithms = ProviderDerivedAlgorithms()
    monkeypatch.setattr(
        algorithms,
        "_chat_json",
        lambda *_args, **kwargs: kwargs["validator"](result) if kwargs.get("validator") else result,
    )
    pages = [
        {
            "pageId": "page-1",
            "pageNumber": 1,
            "analysis": {"page_summary": "summary"},
        }
    ]
    kwargs = {"config": {}}
    if method_name == "build_layer":
        kwargs["layer"] = {
            "name": "汇总",
            "promptType": "segment_summary",
        }
    elif method_name == "build_overview":
        pages = "第1页 summary"
        kwargs["template"] = "story_summary"

    with pytest.raises((ValueError, InsightConflict), match=message):
        getattr(algorithms, method_name)(pages, **kwargs)


def test_provider_timeline_does_not_fallback_after_memory_failure(
    monkeypatch,
) -> None:
    algorithms = ProviderDerivedAlgorithms()
    calls = 0

    def fail_chat_json(*_args, **_kwargs):
        nonlocal calls
        calls += 1
        raise MemoryError("native allocation failed")

    monkeypatch.setattr(algorithms, "_chat_json", fail_chat_json)
    with pytest.raises(MemoryError, match="allocation failed"):
        algorithms.build_timeline(
            [{"pageId": "page-1", "pageNumber": 1, "analysis": {"key_events": []}}],
            context="【剧情导读】事件", config={},
        )
    assert calls == 1


@pytest.mark.parametrize(
    ("method_name", "args", "kwargs", "message"),
    [
        (
            "build_layer",
            ([{"pageId": "page-1", "pageNumber": 1, "analysis": {"page_summary": "summary"}}],),
            {
                "layer": {
                    "name": "汇总",
                    "promptType": "segment_summary",
                },
                "config": {},
            },
            "summary layer response must be a non-empty object",
        ),
        (
            "build_overview",
            ("第1页 summary",),
            {"template": "story_summary", "config": {}},
            "Insight artifact payload must be a non-empty object",
        ),
    ],
)
def test_provider_derived_algorithms_reject_non_object_model_results(
    monkeypatch,
    method_name,
    args,
    kwargs,
    message,
) -> None:
    algorithms = ProviderDerivedAlgorithms()
    monkeypatch.setattr(
        algorithms, "_chat_json",
        lambda *_args, **kwargs: kwargs["validator"]("bad") if kwargs.get("validator") else "bad",
    )

    with pytest.raises((ValueError, InsightConflict), match=message):
        getattr(algorithms, method_name)(*args, **kwargs)


def test_vector_worker_rejects_invalid_store_success_result(
    insight_platform,
    caplog,
) -> None:
    platform = insight_platform
    InsightAnalysisCommandService(platform["engine"]).create_analysis_job(
        command={"bookId": str(platform["book"]["id"]), "scope": "full"},
        idempotency_key="invalid-vector-result-analysis",
    )
    assert _run_job(platform, FakeInsightAlgorithms()) == "completed"
    InsightDerivedCommandService(platform["engine"]).create_job(
        book_id=str(platform["book"]["id"]),
        kind="vector",
        template="default",
        idempotency_key="invalid-vector-result",
    )
    queue = JobQueueRepository(platform["engine"])
    fence = queue.claim_next(worker_epoch_id=platform["epoch_id"])
    if fence is None:
        fence = queue.claim_next(worker_epoch_id=platform["epoch_id"])
    assert fence is not None
    step = queue.next_step(fence)
    assert step is not None

    class InvalidVectorStore:
        def publish_batches(self, **kwargs):
            kwargs["on_batch"](
                "pages",
                kwargs["expected_page_count"],
            )
            kwargs["on_batch"](
                "events",
                kwargs["expected_event_count"],
            )
            return None

    service = InsightDerivedWorkerService(
        data_root=platform["data_root"],
        engine=platform["engine"],
        jobs=queue,
        algorithms=FakeDerivedAlgorithms(),
        vector_store=InvalidVectorStore(),  # type: ignore[arg-type]
    )

    caplog.clear()
    caplog.set_level("INFO", logger="saber.user")
    with pytest.raises(InsightConflict, match="invalid result"):
        service.handle(fence, step)
    assert not any("语义索引生成完成" in record.getMessage() for record in caplog.records)
    with platform["engine"].connect() as connection:
        failed = connection.execute(
            select(vector_generations).where(
                vector_generations.c.book_id == platform["book"]["id"],
                vector_generations.c.is_active.is_(False),
            )
        ).mappings().one()
    assert failed["status"] == "failed"


def test_vector_worker_rejects_malformed_resume_checkpoint(
    insight_platform,
) -> None:
    platform = insight_platform
    InsightAnalysisCommandService(platform["engine"]).create_analysis_job(
        command={"bookId": str(platform["book"]["id"]), "scope": "full"},
        idempotency_key="invalid-vector-checkpoint-analysis",
    )
    assert _run_job(platform, FakeInsightAlgorithms()) == "completed"
    InsightDerivedCommandService(platform["engine"]).create_job(
        book_id=str(platform["book"]["id"]),
        kind="vector",
        template="default",
        idempotency_key="invalid-vector-checkpoint",
    )
    queue = JobQueueRepository(platform["engine"])
    fence = queue.claim_next(worker_epoch_id=platform["epoch_id"])
    if fence is None:
        fence = queue.claim_next(worker_epoch_id=platform["epoch_id"])
    assert fence is not None
    step = queue.next_step(fence)
    assert step is not None
    step["checkpoint"] = {
        "generation": "2",
        "pageCount": 0,
        "eventCount": 0,
        "pageTotal": 2,
        "eventTotal": 2,
        "coverage": 0.0,
    }

    class UnusedVectorStore:
        def publish_batches(self, **_kwargs):
            pytest.fail("malformed checkpoint reached the vector store")

    service = InsightDerivedWorkerService(
        data_root=platform["data_root"],
        engine=platform["engine"],
        jobs=queue,
        algorithms=FakeDerivedAlgorithms(),
        vector_store=UnusedVectorStore(),  # type: ignore[arg-type]
    )
    with pytest.raises(InsightConflict, match="generation must be an integer"):
        service.handle(fence, step)


def test_embedding_batches_reject_malformed_vectors(insight_platform) -> None:
    platform = insight_platform

    class InvalidEmbeddingAlgorithms(FakeDerivedAlgorithms):
        def embed_documents(self, documents, *, config):
            return [[1.0], [1.0, 2.0]]

    service = InsightDerivedWorkerService(
        data_root=platform["data_root"],
        engine=platform["engine"],
        jobs=JobQueueRepository(platform["engine"]),
        algorithms=InvalidEmbeddingAlgorithms(),
        vector_store=FakeVectorStore(),
    )
    records = [
        {"id": "one", "document": "one", "metadata": {}},
        {"id": "two", "document": "two", "metadata": {}},
    ]
    with pytest.raises(InsightConflict, match="dimensions do not match"):
        list(service._embedding_batches(records, config={}))


@pytest.mark.parametrize(
    "result",
    [
        {
            "mode": "enhanced",
            "content": {},
            "events": ["not-an-object"],
            "characters": [],
        },
        {
            "mode": "enhanced",
            "content": {},
            "events": [{"summary": "event"}],
            "characters": [{"name": ""}],
        },
    ],
)
def test_timeline_publication_rejects_malformed_entries(
    insight_platform,
    result,
) -> None:
    platform = insight_platform
    InsightAnalysisCommandService(platform["engine"]).create_analysis_job(
        command={"bookId": str(platform["book"]["id"]), "scope": "full"},
        idempotency_key=f"invalid-timeline-{uuid.uuid4()}",
    )
    assert _run_job(platform, FakeInsightAlgorithms()) == "completed"
    repository = InsightDerivedRepository(platform["engine"])
    frozen = repository.snapshot(book_id=str(platform["book"]["id"]))

    with platform["engine"].begin() as connection:
        with pytest.raises(InsightConflict, match="timeline"):
            repository.publish_timeline(
                connection=connection,
                frozen=frozen,
                result=result,
            )


def test_timeline_publication_rejects_unstable_plot_identities(
    insight_platform,
) -> None:
    platform = insight_platform
    InsightAnalysisCommandService(platform["engine"]).create_analysis_job(
        command={"bookId": str(platform["book"]["id"]), "scope": "full"},
        idempotency_key=f"invalid-timeline-content-{uuid.uuid4()}",
    )
    assert _run_job(platform, FakeInsightAlgorithms()) == "completed"
    repository = InsightDerivedRepository(platform["engine"])
    frozen = repository.snapshot(book_id=str(platform["book"]["id"]))
    invalid_collections = [
        {
            "plot_arcs": [
                {"name": "missing id", "page_range": {"start": 1, "end": 1}}
            ]
        },
        {
            "plot_arcs": [
                {
                    "id": "arc-1",
                    "name": "first",
                    "description": "first description",
                    "page_range": {"start": 1, "end": 1},
                },
                {
                    "id": "arc-1",
                    "name": "second",
                    "description": "second description",
                    "page_range": {"start": 1, "end": 1},
                },
            ]
        },
        {
            "plot_threads": [
                {"id": "thread-1", "name": "thread", "type": "clue"}
            ]
        },
    ]

    for collections in invalid_collections:
        result = {
            "mode": "enhanced",
            "content": {
                "story_summary": "story",
                "requested_mode": "enhanced",
                "actual_mode": "enhanced",
                "fallback_reason": None,
                "degraded": False,
                **collections,
            },
            "events": [
                {
                    "summary": "event",
                    "page_ids": [frozen.pages[0]["pageId"]],
                }
            ],
            "characters": [],
        }
        with platform["engine"].begin() as connection:
            with pytest.raises(InsightConflict, match="timeline plot"):
                repository.publish_timeline(
                    connection=connection,
                    frozen=frozen,
                    result=result,
                )


@pytest.mark.parametrize(
    "event",
    [
        {
            "eventId": "provider-owned-id",
            "summary": "event",
            "page_ids": [],
            "page_numbers": [1],
        },
        {
            "summary": "event",
            "page_ids": ["unknown-page"],
        },
        {
            "summary": "event",
            "page_numbers": [999],
        },
    ],
)
def test_timeline_publication_rejects_reserved_or_unknown_page_references(
    insight_platform,
    event,
) -> None:
    platform = insight_platform
    InsightAnalysisCommandService(platform["engine"]).create_analysis_job(
        command={
            "bookId": str(platform["book"]["id"]),
            "scope": "full",
        },
        idempotency_key=f"invalid-timeline-reference-{uuid.uuid4()}",
    )
    assert _run_job(platform, FakeInsightAlgorithms()) == "completed"
    repository = InsightDerivedRepository(platform["engine"])
    frozen = repository.snapshot(book_id=str(platform["book"]["id"]))
    result = {
        "mode": "enhanced",
        "content": {
            "story_summary": "story",
            "requested_mode": "enhanced",
            "actual_mode": "enhanced",
            "fallback_reason": None,
            "degraded": False,
        },
        "events": [event],
        "characters": [],
    }

    with platform["engine"].begin() as connection:
        with pytest.raises(InsightConflict, match="timeline"):
            repository.publish_timeline(
                connection=connection,
                frozen=frozen,
                result=result,
            )


def test_vector_store_reports_and_removes_only_unowned_collections(
    insight_platform,
    isolated_chromadb_modules,
) -> None:
    platform = insight_platform
    book_id = str(platform["book"]["id"])
    store = InsightVectorStore(platform["data_root"])
    assert store.path == platform["data_root"] / "chroma"
    store.publish(
        book_id=book_id,
        generation=1,
        page_records=(),
        page_embeddings=(),
        event_records=(),
        event_embeddings=(),
    )
    store.publish(
        book_id=book_id,
        generation=2,
        page_records=(),
        page_embeddings=(),
        event_records=(),
        event_embeddings=(),
    )
    with platform["engine"].begin() as connection:
        connection.execute(
            vector_generations.insert().values(
                id=str(uuid.uuid4()),
                book_id=book_id,
                generation=1,
                status="ready",
                dependency_fingerprint="a" * 64,
                is_active=True,
            )
        )

    expected = set(store.names(book_id, 1))
    orphaned = set(store.names(book_id, 2))
    inspection = store.inspect_collections(platform["engine"])
    assert set(inspection.expected) == expected
    assert set(inspection.missing) == set()
    assert set(inspection.orphaned) == orphaned

    assert store.collect_orphan_collections(platform["engine"]) == 2
    after = store.inspect_collections(platform["engine"])
    assert set(after.actual) == expected
    assert after.missing == ()
    assert after.orphaned == ()


def test_page_analysis_schema_requires_current_exact_page_result() -> None:
    normalized = normalize_page_analysis(
        {
            "pages": [
                {
                    "page_number": 1,
                    "page_summary": "当前页面",
                    "key_events": [],
                    "continuity_notes": "",
                    "warnings": [],
                }
            ]
        },
        page_id="page",
        source_asset_id="asset",
        source_checksum="0" * 64,
        page_number=1,
    )
    assert normalized["page_number_snapshot"] == 1
    assert normalized["page_summary"] == "当前页面"

    with pytest.raises(InvalidPageAnalysis, match="page_number must be 1"):
        normalize_page_analysis(
            {
                "pages": [
                    {
                        "page_number": 2,
                        "page_summary": "wrong page 2",
                        "key_events": [],
                        "continuity_notes": "",
                        "warnings": [],
                    },
                ]
            },
            page_id="page",
            source_asset_id="asset",
            source_checksum="0" * 64,
            page_number=1,
        )
    with pytest.raises(InvalidPageAnalysis, match="contain only pages"):
        normalize_page_analysis(
            {"page_summary": ""},
            page_id="page",
            source_asset_id="asset",
            source_checksum="0" * 64,
            page_number=1,
        )


def test_page_analysis_schema_rejects_legacy_defaults_and_allows_large_results() -> None:
    base_page = {
        "page_number": 1,
        "page_summary": "摘要",
        "key_events": [],
        "continuity_notes": "",
        "warnings": [],
    }
    for invalid in (
        {"pages": [{**base_page, "scene": "legacy"}]},
        {"pages": [{key: value for key, value in base_page.items() if key != "warnings"}]},
        {
            "pages": [
                {
                    **base_page,
                    "key_events": [{"summary": "事件", "importance": "unexpected"}],
                }
            ]
        },
    ):
        with pytest.raises(InvalidPageAnalysis):
            normalize_page_analysis(
                invalid,
                page_id="page",
                source_asset_id="asset",
                source_checksum="0" * 64,
                page_number=1,
            )

    events = [
        {"summary": f"事件 {index}", "importance": "normal"}
        for index in range(101)
    ]
    result = normalize_page_analysis(
        {
            "pages": [
                {
                    **base_page,
                    "page_summary": "摘要" * 20_001,
                    "key_events": events,
                }
            ]
        },
        page_id="page",
        source_asset_id="asset",
        source_checksum="0" * 64,
        page_number=1,
    )
    assert len(result["key_events"]) == 101
    assert len(result["page_summary"]) > 20_000


def test_browser_cannot_supply_provider_or_prompt_configuration() -> None:
    with pytest.raises(ValueError, match="unknown Insight command fields"):
        from src.backend_v2.insight.commands import normalize_analysis_command

        normalize_analysis_command(
            {
                "bookId": "book",
                "scope": "full",
                "vlm": {"apiKey": "must-not-enter-command"},
            }
        )


@pytest.mark.parametrize(
    ("command", "message"),
    (
        ({"bookId": 7, "scope": "full"}, "bookId is required"),
        ({"bookId": "book", "scope": 7}, "scope must be"),
        (
            {"bookId": "book", "scope": "full", "force": 1},
            "unknown Insight command fields",
        ),
        (
            {"bookId": "book", "scope": "chapter", "chapterIds": [7]},
            "chapterIds must contain non-empty strings",
        ),
    ),
)
def test_analysis_command_rejects_scalar_coercion(
    command: dict[str, object],
    message: str,
) -> None:
    from src.backend_v2.insight.commands import normalize_analysis_command

    with pytest.raises(ValueError, match=message):
        normalize_analysis_command(command)


def test_analysis_replay_requires_current_run_id(
    insight_platform,
    monkeypatch,
) -> None:
    service = InsightAnalysisCommandService(insight_platform["engine"])
    monkeypatch.setattr(
        service.jobs,
        "idempotency_replay",
        lambda **_kwargs: {"jobIds": [str(uuid.uuid4())]},
    )

    with pytest.raises(ValueError, match="Insight replay runId"):
        service.create_analysis_job(
            command={
                "bookId": str(insight_platform["book"]["id"]),
                "scope": "full",
            },
            idempotency_key="retired-replay-shape",
        )


def test_analysis_job_admission_rejects_a_raced_page_order(
    insight_platform,
    monkeypatch,
) -> None:
    platform = insight_platform
    service = InsightAnalysisCommandService(platform["engine"])
    original_create_batch = service.jobs.create_batch

    def create_after_reorder(**kwargs):
        content = ContentRepository(platform["engine"])
        chapter = content.list_chapters(str(platform["book"]["id"]))[
            "chapters"
        ][0]
        content.reorder_pages(
            chapter_id=str(chapter["id"]),
            ordered_ids=list(reversed(platform["page_ids"])),
            base_revision=int(chapter["pageOrderRevision"]),
        )
        return original_create_batch(**kwargs)

    monkeypatch.setattr(service.jobs, "create_batch", create_after_reorder)
    with pytest.raises(InsightConflict, match="targets changed"):
        service.create_analysis_job(
            command={
                "bookId": str(platform["book"]["id"]),
                "scope": "full",
            },
            idempotency_key="analysis-admission-order-race",
        )
    with platform["engine"].connect() as connection:
        assert connection.execute(select(analysis_runs.c.id)).first() is None
        assert connection.execute(
            select(jobs.c.id).where(jobs.c.kind == "insight_analysis")
        ).first() is None


def test_page_run_preview_validates_the_run_and_pending_target(
    insight_platform,
) -> None:
    platform = insight_platform
    accepted = InsightAnalysisCommandService(
        platform["engine"]
    ).create_analysis_job(
        command={
            "bookId": str(platform["book"]["id"]),
            "scope": "full",
        },
        idempotency_key="page-preview-pending-run",
    )
    repository = InsightRepository(platform["engine"])
    detail = repository.page_detail(
        page_id=platform["page_ids"][0],
        run_id=str(accepted["runId"]),
    )
    assert detail["preview"] is True
    assert detail["analysisState"] == "running"
    assert detail["analysis"] is None
    with pytest.raises(InsightNotFound, match="analysis run"):
        repository.page_detail(
            page_id=platform["page_ids"][0],
            run_id=str(uuid.uuid4()),
        )


@pytest.mark.parametrize("selector", ("chapterId", "pageId"))
def test_analysis_command_rejects_retired_singular_selectors(
    selector: str,
) -> None:
    from src.backend_v2.insight.commands import normalize_analysis_command

    with pytest.raises(ValueError, match="unknown Insight command fields"):
        normalize_analysis_command(
            {
                "bookId": "book",
                "scope": "chapter" if selector == "chapterId" else "page",
                selector: "target",
            }
        )


def test_queued_full_run_cancel_converges_without_publication(
    insight_platform,
) -> None:
    platform = insight_platform
    accepted = InsightAnalysisCommandService(
        platform["engine"]
    ).create_analysis_job(
        command={
            "bookId": str(platform["book"]["id"]),
            "scope": "full",
        },
        idempotency_key="cancel-before-claim",
    )
    queue = JobQueueRepository(platform["engine"])
    cancelled = queue.request_cancel(str(accepted["jobIds"][0]))
    assert cancelled["status"] == "cancelled"
    run = InsightRepository(platform["engine"]).get_run(
        str(accepted["runId"])
    )
    assert run["status"] == "cancelled"
    with platform["engine"].connect() as connection:
        assert connection.execute(
            select(analysis_heads.c.id).where(
                analysis_heads.c.book_id == platform["book"]["id"]
            )
        ).all() == []


def test_continuation_config_is_strict_without_arbitrary_upper_bounds(
    insight_platform,
) -> None:
    platform = insight_platform
    project_id = str(uuid.uuid4())
    with platform["engine"].begin() as connection:
        connection.execute(
            insert(continuation_projects).values(
                id=project_id,
                book_id=platform["book"]["id"],
                revision=1,
                payload_json=json.dumps(
                    {
                        "pageCount": 15,
                        "styleReferencePages": 3,
                        "direction": "",
                        "analysisInputs": [
                            {
                                "resultId": str(uuid.uuid4()),
                                "pageId": platform["page_ids"][0],
                                "pageNumber": 1,
                                "currentSourceChecksum": "0" * 64,
                            }
                        ],
                        "analysisInputFingerprint": "0" * 64,
                    }
                ),
            )
        )
    repository = ContinuationRepository(platform["engine"])

    for invalid in (
        {"pageCount": "2", "styleReferencePages": 3, "direction": ""},
        {"pageCount": True, "styleReferencePages": 3, "direction": ""},
        {"pageCount": 0, "styleReferencePages": 3, "direction": ""},
        {"pageCount": 2, "styleReferencePages": 0, "direction": ""},
        {"pageCount": 2, "styleReferencePages": 3},
        {
            "pageCount": 2,
            "styleReferencePages": 3,
            "direction": "",
            "legacy": True,
        },
    ):
        with pytest.raises(ValueError):
            repository.update_project(
                idempotency_key="invalid-continuation-project-update",
                project_id=project_id,
                base_revision=1,
                config=invalid,
            )

    updated = repository.update_project(
        idempotency_key="valid-continuation-project-update",
        project_id=project_id,
        base_revision=1,
        config={
            "pageCount": 250,
            "styleReferencePages": 50,
            "direction": "继续前进",
        },
    )
    assert repository.update_project(
        idempotency_key="valid-continuation-project-update",
        project_id=project_id,
        base_revision=1,
        config={
            "pageCount": 250,
            "styleReferencePages": 50,
            "direction": "继续前进",
        },
    ) == updated
    with pytest.raises(InsightConflict, match="Idempotency-Key"):
        repository.update_project(
            idempotency_key="valid-continuation-project-update",
            project_id=project_id,
            base_revision=1,
            config={
                "pageCount": 251,
                "styleReferencePages": 50,
                "direction": "继续前进",
            },
        )
    assert updated["config"] == {
        "pageCount": 250,
        "styleReferencePages": 50,
        "direction": "继续前进",
    }
    with platform["engine"].begin() as connection:
        connection.execute(
            insert(continuation_pages),
            [
                {
                    "id": str(uuid.uuid4()),
                    "project_id": project_id,
                    "ordinal": ordinal,
                    "revision": 1,
                    "payload_json": json.dumps(
                        {
                            "storyText": "",
                            "continuityText": "",
                            "dialogueText": "",
                            "characters": [],
                            "finalPrompt": "",
                            "status": "pending",
                        }
                    ),
                }
                for ordinal in (1, 2, 250)
            ],
        )
    shrunk = repository.update_project(
        idempotency_key="shrink-continuation-project",
        project_id=project_id,
        base_revision=updated["revision"],
        config={
            "pageCount": 2,
            "styleReferencePages": 50,
            "direction": "继续前进",
        },
    )
    assert [page["ordinal"] for page in shrunk["pages"]] == [1, 2]
    non_image = AssetStorageService(
        platform["data_root"],
        platform["engine"],
    ).publish_bytes(
        b"not an image",
        extension="bin",
        mime_type="application/octet-stream",
    )
    with pytest.raises(ValueError, match="must be images"):
        repository.set_project_references(
            idempotency_key="invalid-continuation-reference",
            project_id=project_id,
            base_revision=shrunk["revision"],
            asset_ids=[non_image.id],
        )
    with platform["engine"].begin() as connection:
        connection.execute(
            update(continuation_projects)
            .where(continuation_projects.c.id == project_id)
            .values(
                payload_json=json.dumps(
                    {
                        "pageCount": 2,
                        "styleReferencePages": 50,
                        "direction": "旧结构",
                    }
                )
            )
        )
    with pytest.raises(InsightConflict, match="clear the project"):
        repository.bootstrap(book_id=str(platform["book"]["id"]))


def test_continuation_commands_reject_ambiguous_ordinals(
    insight_platform,
) -> None:
    platform = insight_platform
    project_id = str(uuid.uuid4())
    with platform["engine"].begin() as connection:
        connection.execute(
            insert(continuation_projects).values(
                id=project_id,
                book_id=platform["book"]["id"],
                revision=1,
                payload_json=json.dumps(
                    {
                        "pageCount": 2,
                        "styleReferencePages": 3,
                        "direction": "",
                        "analysisInputs": [
                            {
                                "resultId": str(uuid.uuid4()),
                                "pageId": platform["page_ids"][0],
                                "pageNumber": 1,
                                "currentSourceChecksum": "0" * 64,
                            }
                        ],
                        "analysisInputFingerprint": "0" * 64,
                    }
                ),
            )
        )
    commands = ContinuationCommandService(platform["engine"])

    for invalid in ([], [1, 1], [0], [True]):
        with pytest.raises(ValueError, match="ordinals"):
            commands.create_pages_job(
                book_id=str(platform["book"]["id"]),
                ordinals=invalid,
                idempotency_key=f"invalid-pages-{invalid}",
            )
        with pytest.raises(ValueError, match="ordinals"):
            commands.create_images_job(
                book_id=str(platform["book"]["id"]),
                ordinals=invalid,
                idempotency_key=f"invalid-images-{invalid}",
            )

    with pytest.raises(ValueError, match="out of range"):
        commands.create_pages_job(
            book_id=str(platform["book"]["id"]),
            ordinals=[3],
            idempotency_key="invalid-pages-range",
        )
    with pytest.raises(ValueError, match="out of range"):
        commands.create_images_job(
            book_id=str(platform["book"]["id"]),
            ordinals=[1],
            idempotency_key="invalid-images-range",
        )


def test_continuation_http_commands_reject_missing_or_ignored_fields(
    insight_platform,
) -> None:
    platform = insight_platform
    app = Flask("continuation-validation-test")
    app.register_blueprint(
        create_insight_blueprint(
            engine=platform["engine"],
            data_root=platform["data_root"],
            profile=LOCAL_PROFILE,
        )
    )
    client = app.test_client()
    headers = {"Idempotency-Key": "strict-continuation-command"}
    requests = (
        client.patch(
            "/api/v2/insight/continuation/projects/project-id",
            headers=headers,
            json={
                "baseRevision": "1",
                "config": {
                    "pageCount": 1,
                    "styleReferencePages": 1,
                    "direction": "",
                },
            },
        ),
        client.post(
            "/api/v2/insight/continuation/projects/project-id/characters",
            headers=headers,
            json={"name": "主角", "aliases": [], "payload": {}},
        ),
        client.post(
            f"/api/v2/insight/books/{platform['book']['id']}/continuation/jobs",
            headers=headers,
            json={"kind": "pages", "ordinals": []},
        ),
        client.post(
            f"/api/v2/insight/books/{platform['book']['id']}/continuation/jobs",
            headers=headers,
            json={"kind": "images", "artDirection": "  "},
        ),
        client.post(
            f"/api/v2/insight/books/{platform['book']['id']}/continuation/jobs",
            headers=headers,
            json={"kind": "images", "artDirection": "粉彩", "redraw": {}},
        ),
        client.post(
            f"/api/v2/insight/books/{platform['book']['id']}/continuation/jobs",
            headers=headers,
            json={"kind": "script", "format": "zip"},
        ),
        client.post(
            f"/api/v2/insight/books/{platform['book']['id']}/continuation/jobs",
            headers=headers,
            json={"kind": "export"},
        ),
        client.patch(
            "/api/v2/insight/continuation/forms/form-id",
            headers=headers,
            json={"baseRevision": 1, "name": "常服"},
        ),
    )

    assert [response.status_code for response in requests] == [422] * len(requests)
    assert all(
        response.get_json()["error"]["code"] == "validation_error"
        for response in requests
    )


@pytest.mark.parametrize(
    "response",
    (
        {
            "storyText": "剧情",
            "continuityText": "",
            "dialogueText": "",
            "characters": [],
            "finalPrompt": "",
        },
        {
            "storyText": "剧情",
            "continuityText": "",
            "dialogueText": "",
            "characters": "主角",
            "finalPrompt": "prompt",
        },
        {
            "storyText": "剧情",
            "continuityText": "",
            "dialogueText": "",
            "characters": [{"name": "主角"}],
            "finalPrompt": "prompt",
        },
    ),
)
def test_continuation_page_generation_rejects_malformed_provider_results(
    monkeypatch,
    response: Mapping[str, Any],
) -> None:
    monkeypatch.setattr(
        ProviderDerivedAlgorithms,
        "_chat_json",
        staticmethod(lambda *_args, **kwargs: kwargs["validator"](response)),
    )

    with pytest.raises(ValueError, match="continuation page response"):
        DefaultContinuationAlgorithms().generate_page(
            ordinal=1,
            script="script",
            previous=None,
            config={},
        )


def test_continuation_model_writes_only_one_storyboard(monkeypatch):
    def complete(prompt, *, config, validator):
        assert '"finalPrompt"' not in prompt
        return validator({
            "storyText": "二人看告示牌", "continuityText": "", "characters": ["甲"], "readingOrder": "rtl",
            "characterFormIds": {"甲": "invented"},
            "panels": [{"action": "甲抬手指向牌面", "dialogue": [
                {"speaker": "甲", "text": "还有两处。", "direction": "vertical", "box": [50, 90, 120, 590]},
            ]}],
        })

    monkeypatch.setattr(ProviderDerivedAlgorithms, "_chat_json", staticmethod(complete))
    page = DefaultContinuationAlgorithms().generate_page(ordinal=1, script="剧本", previous=None, config={})
    assert page["dialogueText"] == "甲：还有两处。"
    assert page["finalPrompt"] == "" and "drawingNotes" not in page
    assert "characterFormIds" not in page


def test_continuation_dtos_keep_every_generated_image_version(
    insight_platform,
) -> None:
    platform = insight_platform
    project_id = str(uuid.uuid4())
    character_id = str(uuid.uuid4())
    form_id = str(uuid.uuid4())
    continuation_page_id = str(uuid.uuid4())
    storage = AssetStorageService(platform["data_root"], platform["engine"])
    generated_assets = [
        storage.publish_bytes(
            f"version-{version}".encode(),
            extension="bin",
            mime_type="application/octet-stream",
        )
        for version in range(1, 7)
    ]
    with platform["engine"].begin() as connection:
        connection.execute(
            insert(continuation_projects).values(
                id=project_id,
                book_id=platform["book"]["id"],
                revision=1,
                payload_json=json.dumps(
                    {
                        "pageCount": 1,
                        "styleReferencePages": 1,
                        "direction": "",
                        "analysisInputs": [
                            {
                                "resultId": str(uuid.uuid4()),
                                "pageId": platform["page_ids"][0],
                                "pageNumber": 1,
                                "currentSourceChecksum": "0" * 64,
                            }
                        ],
                        "analysisInputFingerprint": "0" * 64,
                    }
                ),
            )
        )
        connection.execute(
            insert(continuation_characters).values(
                id=character_id,
                project_id=project_id,
                name="主角",
                aliases_json="[]",
                payload_json="{}",
                revision=1,
            )
        )
        connection.execute(
            insert(continuation_character_forms).values(
                id=form_id,
                character_id=character_id,
                name="常服",
                payload_json="{}",
                revision=1,
            )
        )
        connection.execute(
            insert(continuation_pages).values(
                id=continuation_page_id,
                project_id=project_id,
                ordinal=1,
                revision=1,
                payload_json=json.dumps(
                    {
                        "storyText": "",
                        "continuityText": "",
                        "dialogueText": "",
                        "characters": [],
                        "finalPrompt": "",
                        "status": "pending",
                    }
                ),
            )
        )
        connection.execute(
            insert(continuation_form_image_versions),
            [
                {
                    "id": str(uuid.uuid4()),
                    "form_id": form_id,
                    "asset_id": asset.id,
                    "thumbnail_asset_id": asset.id,
                    "version": version,
                    "is_adopted": version == 1,
                }
                for version, asset in enumerate(generated_assets, start=1)
            ],
        )
        connection.execute(
            insert(continuation_image_versions),
            [
                {
                    "id": str(uuid.uuid4()),
                    "continuation_page_id": continuation_page_id,
                    "asset_id": asset.id,
                    "thumbnail_asset_id": asset.id,
                    "version": version,
                    "is_active": version == 6,
                }
                for version, asset in enumerate(generated_assets, start=1)
            ],
        )

    repository = ContinuationRepository(platform["engine"])
    forms = repository.list_forms(project_id=project_id)["items"]
    project = repository.bootstrap(
        book_id=str(platform["book"]["id"])
    )["project"]

    assert [value["version"] for value in forms[0]["imageVersions"]] == [
        6,
        5,
        4,
        3,
        2,
        1,
    ]
    assert [
        value["version"] for value in project["pages"][0]["imageVersions"]
    ] == [6, 5, 4, 3, 2, 1]


def test_continuation_script_and_page_loops_are_worker_owned(
    insight_platform,
    monkeypatch,
) -> None:
    platform = insight_platform
    InsightAnalysisCommandService(platform["engine"]).create_analysis_job(
        command={
            "bookId": str(platform["book"]["id"]),
            "scope": "full",
        },
        idempotency_key="continuation-analysis",
    )
    assert _run_job(platform, FakeInsightAlgorithms()) == "completed"
    repository = ContinuationRepository(platform["engine"])
    project = repository.sync_latest(
        idempotency_key="continuation-sync-initial",
        book_id=str(platform["book"]["id"])
    )
    assert repository.sync_latest(
        idempotency_key="continuation-sync-initial",
        book_id=str(platform["book"]["id"]),
    ) == project
    original_run_id = project["sourceRunId"]
    InsightAnalysisCommandService(platform["engine"]).create_analysis_job(
        command={
            "bookId": str(platform["book"]["id"]),
            "scope": "full",
        },
        idempotency_key="continuation-newer-analysis",
    )
    assert _run_job(platform, FakeInsightAlgorithms()) == "completed"
    project = repository.update_project(
        idempotency_key="continuation-config-update",
        project_id=str(project["projectId"]),
        base_revision=int(project["revision"]),
        config={
            "pageCount": 2,
            "styleReferencePages": 2,
            "direction": "继续冒险",
        },
    )
    commands = ContinuationCommandService(platform["engine"])
    queue = JobQueueRepository(platform["engine"])
    algorithms = FakeContinuationAlgorithms()
    worker = ContinuationWorkerService(
        data_root=platform["data_root"],
        engine=platform["engine"],
        jobs=queue,
        algorithms=algorithms,
    )
    script_job = commands.create_script_job(
        book_id=str(platform["book"]["id"]),
        idempotency_key="continuation-script",
    )
    fence = queue.claim_next(worker_epoch_id=platform["epoch_id"])
    assert fence is not None
    while (step := queue.next_step(fence)) is not None:
        assert worker.handle(fence, step)["__already_published__"]
    assert queue.finish_if_complete(fence) == "completed"
    assert project["sourceRunId"] == original_run_id
    assert "第 1 页摘要" in algorithms.script_contexts[0]["bookContext"]
    assert "第 2 页摘要" in algorithms.script_contexts[0]["bookContext"]
    assert "artifacts" not in algorithms.script_contexts[0]
    source = repository.story_source(project_id=project["projectId"])
    assert source["content"] == algorithms.script_contexts[0]["bookContext"]
    assert [p["pageId"] for p in source["pages"]] == list(platform["page_ids"])

    script_before_race = repository.bootstrap(
        book_id=str(platform["book"]["id"])
    )["project"]["script"]
    original_create_batch = commands.jobs.create_batch

    def create_batch_after_script_edit(**kwargs):
        repository.update_script(
            idempotency_key="continuation-script-race-edit",
            project_id=str(project["projectId"]),
            base_revision=int(script_before_race["revision"]),
            content=str(script_before_race["content"]),
        )
        return original_create_batch(**kwargs)

    monkeypatch.setattr(
        commands.jobs,
        "create_batch",
        create_batch_after_script_edit,
    )
    with pytest.raises(InsightConflict, match="script changed"):
        commands.create_pages_job(
            book_id=str(platform["book"]["id"]),
            ordinals=None,
            idempotency_key="continuation-pages-raced",
        )
    monkeypatch.setattr(
        commands.jobs,
        "create_batch",
        original_create_batch,
    )
    with platform["engine"].connect() as connection:
        assert list(connection.execute(select(continuation_pages.c.id))) == []

    initial_pages_job = commands.create_pages_job(
        book_id=str(platform["book"]["id"]),
        ordinals=None,
        idempotency_key="continuation-pages",
    )
    pending_pages = repository.bootstrap(
        book_id=str(platform["book"]["id"])
    )["project"]["pages"]
    assert [page["payload"] for page in pending_pages] == [
        {
            "storyText": "",
            "continuityText": "",
            "dialogueText": "",
            "characters": [],
            "finalPrompt": "",
            "status": "pending",
        }
    ] * 2
    fence = queue.claim_next(worker_epoch_id=platform["epoch_id"])
    assert fence is not None
    while (step := queue.next_step(fence)) is not None:
        assert worker.handle(fence, step)["__already_published__"]
    assert queue.finish_if_complete(fence) == "completed"
    bootstrap_statements: list[str] = []

    def record_bootstrap_statement(
        _connection,
        _cursor,
        statement: str,
        _parameters,
        _context,
        _executemany,
    ) -> None:
        bootstrap_statements.append(statement.upper())

    event.listen(
        platform["engine"],
        "before_cursor_execute",
        record_bootstrap_statement,
    )
    try:
        restored = repository.bootstrap(
            book_id=str(platform["book"]["id"])
        )["project"]
    finally:
        event.remove(
            platform["engine"],
            "before_cursor_execute",
            record_bootstrap_statement,
        )
    assert sum(
        "FROM CONTINUATION_IMAGE_VERSIONS" in statement
        for statement in bootstrap_statements
    ) == 1
    assert restored["script"]["content"].startswith("第1页")
    assert [page["payload"]["storyText"] for page in restored["pages"]] == [
        "第 1 页剧情",
        "第 2 页剧情",
    ]
    original_page_revisions = [
        int(page["revision"]) for page in restored["pages"]
    ]
    skip_job = commands.create_pages_job(
        book_id=str(platform["book"]["id"]),
        ordinals=[1],
        idempotency_key="continuation-pages-existing-content",
    )
    fence = queue.claim_next(worker_epoch_id=platform["epoch_id"])
    assert fence is not None
    while (step := queue.next_step(fence)) is not None:
        assert worker.handle(fence, step)["__already_published__"]
    assert queue.finish_if_complete(fence) == "completed"
    skipped_detail = queue.get_job(str(skip_job["jobIds"][0]))
    assert skipped_detail["counts"]["skipped"] == 1
    assert skipped_detail["counts"]["failed"] == 0
    commands.create_script_job(
        book_id=str(platform["book"]["id"]),
        idempotency_key="continuation-script-regenerate",
    )
    fence = queue.claim_next(worker_epoch_id=platform["epoch_id"])
    assert fence is not None
    while (step := queue.next_step(fence)) is not None:
        assert worker.handle(fence, step)["__already_published__"]
    assert queue.finish_if_complete(fence) == "completed"
    assert commands.create_pages_job(
        book_id=str(platform["book"]["id"]),
        ordinals=None,
        idempotency_key="continuation-pages",
    ) == initial_pages_job
    assert commands.create_script_job(
        book_id=str(platform["book"]["id"]),
        idempotency_key="continuation-script",
    ) == script_job
    script_refreshed = repository.bootstrap(
        book_id=str(platform["book"]["id"])
    )["project"]
    assert [
        page["payload"]["storyText"] for page in script_refreshed["pages"]
    ] == ["第 1 页剧情", "第 2 页剧情"]
    assert [
        page["payload"]["staleReason"]
        for page in script_refreshed["pages"]
    ] == ["script_changed", "script_changed"]
    assert [
        int(page["revision"]) for page in script_refreshed["pages"]
    ] == [revision + 1 for revision in original_page_revisions]

    pages_job = commands.create_pages_job(
        book_id=str(platform["book"]["id"]),
        ordinals=None,
        idempotency_key="continuation-pages-after-script",
    )
    fence = queue.claim_next(worker_epoch_id=platform["epoch_id"])
    assert fence is not None
    while (step := queue.next_step(fence)) is not None:
        assert worker.handle(fence, step)["__already_published__"]
    assert queue.finish_if_complete(fence) == "completed"
    assert commands.create_pages_job(
        book_id=str(platform["book"]["id"]),
        ordinals=None,
        idempotency_key="continuation-pages-after-script",
    ) == pages_job
    editable_page = repository.bootstrap(
        book_id=str(platform["book"]["id"])
    )["project"]["pages"][0]
    page_update_input = {
        "idempotency_key": "continuation-page-manual-edit",
        "page_id": str(editable_page["continuationPageId"]),
        "base_revision": int(editable_page["revision"]),
        "payload": {
            **editable_page["payload"],
            "drawingNotes": editable_page["payload"]["finalPrompt"] + "，近景",
        },
    }
    updated_page = repository.update_page(**page_update_input)
    assert repository.update_page(**page_update_input) == updated_page

    original_generate_image = algorithms.generate_image
    image_attempt = 0

    def fail_first_image(**kwargs):
        nonlocal image_attempt
        image_attempt += 1
        if image_attempt == 1:
            raise RuntimeError("injected first image failure")
        return original_generate_image(**kwargs)

    monkeypatch.setattr(algorithms, "generate_image", fail_first_image)
    failed_images_job = commands.create_images_job(
        book_id=str(platform["book"]["id"]),
        ordinals=None,
        idempotency_key="continuation-images-first-fails",
    )
    fence = queue.claim_next(worker_epoch_id=platform["epoch_id"])
    assert fence is not None
    while (step := queue.next_step(fence)) is not None:
        try:
            assert worker.handle(fence, step)["__already_published__"]
        except RuntimeError as exc:
            assert str(exc) == "injected first image failure"
            queue.fail_step(
                fence,
                step_id=str(step["stepId"]),
                code="INJECTED_IMAGE_FAILURE",
                message=str(exc),
            )
    assert queue.finish_if_complete(fence) == "completed_with_errors"
    failed_detail = queue.get_job(str(failed_images_job["jobIds"][0]))
    assert failed_detail["counts"]["failed"] == 1
    assert failed_detail["counts"]["completed"] == 1
    monkeypatch.setattr(algorithms, "generate_image", original_generate_image)

    images_job = commands.create_images_job(
        book_id=str(platform["book"]["id"]),
        ordinals=None,
        idempotency_key="continuation-images",
    )
    fence = queue.claim_next(worker_epoch_id=platform["epoch_id"])
    assert fence is not None
    first_image_step = queue.next_step(fence)
    assert first_image_step is not None
    assert first_image_step["itemOrdinal"] == 1
    assert worker.handle(fence, first_image_step)["__already_published__"]
    second_image_step = queue.next_step(fence)
    assert second_image_step is not None
    assert second_image_step["itemOrdinal"] == 2
    first_target = first_image_step["config"]["targets"][0]
    second_target = second_image_step["config"]["targets"][1]
    candidate_ids = second_target["referenceAssetIds"]
    assert len(candidate_ids) == 2
    assert candidate_ids == first_target["referenceAssetIds"]
    assert candidate_ids == second_image_step["config"]["initialReferenceAssetIds"]
    reference_roles = {
        f"continuation_reference_{int(second_target['ordinal']):06d}_{index:03d}": asset_id
        for index, asset_id in enumerate(candidate_ids, start=1)
    }
    frozen = queue.bind_explicit_item_inputs(
        fence,
        item_id=str(second_image_step["itemId"]),
        assets_by_role=reference_roles,
    )
    rebound = queue.bind_explicit_item_inputs(
        fence,
        item_id=str(second_image_step["itemId"]),
        assets_by_role={
            role: candidate_ids[-index]
            for index, role in enumerate(reference_roles, start=1)
        },
    )
    assert {
        role: value["id"] for role, value in rebound.items()
    } == {
        role: value["id"] for role, value in frozen.items()
    }
    assert worker.handle(fence, second_image_step)["__already_published__"]
    assert algorithms.image_reference_paths[-2] == algorithms.image_reference_paths[-1]
    assert "本页分镜：第 1 页剧情" in algorithms.image_prompts[-2]
    assert "绘制说明：page 1，近景" in algorithms.image_prompts[-2]
    assert queue.next_step(fence) is None
    assert queue.finish_if_complete(fence) == "completed"
    assert commands.create_images_job(
        book_id=str(platform["book"]["id"]),
        ordinals=None,
        idempotency_key="continuation-images",
    ) == images_job
    generated_page = repository.bootstrap(
        book_id=str(platform["book"]["id"])
    )["project"]["pages"][0]
    drawn_again = repository.bootstrap(
        book_id=str(platform["book"]["id"])
    )["project"]["pages"][1]
    assert [(version["version"], version["active"]) for version in drawn_again["imageVersions"]] == [
        (2, False), (1, True)
    ]
    activation_input = {
        "idempotency_key": "continuation-image-activate",
        "continuation_page_id": str(drawn_again["continuationPageId"]),
        "version": 2,
    }
    assert generated_page["imageVersions"][0]["active"] is True
    activated = repository.switch_image_version(**activation_input)
    assert repository.switch_image_version(**activation_input) == activated
    assert repository.bootstrap(book_id=str(platform["book"]["id"]))["project"]["pages"][1][
        "imageVersions"
    ][0]["active"] is True

    exported = commands.create_export_job(
        book_id=str(platform["book"]["id"]),
        output_format="zip",
        idempotency_key="continuation-export",
    )
    fence = queue.claim_next(worker_epoch_id=platform["epoch_id"])
    assert fence is not None
    while (step := queue.next_step(fence)) is not None:
        assert worker.handle(fence, step)["__already_published__"]
    assert queue.finish_if_complete(fence) == "completed"
    assert commands.create_export_job(
        book_id=str(platform["book"]["id"]),
        output_format="zip",
        idempotency_key="continuation-export",
    ) == exported
    detail = queue.get_job(str(exported["jobIds"][0]))
    assert detail["artifacts"][0]["kind"] == "continuation_export"

    before_manual_edit = repository.bootstrap(
        book_id=str(platform["book"]["id"])
    )["project"]
    script_update_input = {
        "idempotency_key": "continuation-script-manual-edit",
        "project_id": str(before_manual_edit["projectId"]),
        "base_revision": int(before_manual_edit["script"]["revision"]),
        "content": "手工改写后的脚本",
    }
    updated_script = repository.update_script(**script_update_input)
    assert repository.update_script(**script_update_input) == updated_script
    after_manual_edit = repository.bootstrap(
        book_id=str(platform["book"]["id"])
    )["project"]
    assert [
        page["payload"]["storyText"] for page in after_manual_edit["pages"]
    ] == ["第 1 页剧情", "第 2 页剧情"]
    assert all(
        page["payload"]["staleReason"] == "script_changed"
        for page in after_manual_edit["pages"]
    )
    assert [page["revision"] for page in after_manual_edit["pages"]] == [
        int(page["revision"]) + 1 for page in before_manual_edit["pages"]
    ]


def test_continuation_typesetting_updates_adopted_art_and_preserves_native_text(
    insight_platform,
) -> None:
    platform = insight_platform
    engine = platform["engine"]
    book_id = str(platform["book"]["id"])
    app = Flask("continuation-typesetting-test")
    app.register_blueprint(
        create_insight_blueprint(engine=engine, data_root=platform["data_root"], profile=LOCAL_PROFILE)
    )
    client = app.test_client()
    url = f"/api/v2/insight/books/{book_id}/continuation/typesetting"
    assert client.post(url, json={"page": 2}).status_code == 404

    InsightAnalysisCommandService(engine).create_analysis_job(
        command={"bookId": book_id, "scope": "full"},
        idempotency_key="typesetting-analysis",
    )
    assert _run_job(platform, FakeInsightAlgorithms()) == "completed"
    repository = ContinuationRepository(engine)
    project = repository.sync_latest(book_id=book_id, idempotency_key="typesetting-sync")
    assert "typesettingChapterId" not in project
    assert client.post(url, json={}).status_code == 409

    def adopt_art(ordinal: int, *, dialogue: list[dict] | None = None) -> str:
        page_id = str(uuid.uuid4())
        with engine.begin() as connection:
            source = connection.execute(
                select(page_assets.c.asset_id).where(
                    page_assets.c.page_id == platform["page_ids"][ordinal - 1],
                    page_assets.c.role == "source",
                )
            ).scalar_one()
            connection.execute(
                insert(continuation_pages).values(
                    id=page_id, project_id=project["projectId"], ordinal=ordinal,
                    payload_json=json.dumps({
                        "storyText": "分镜", "continuityText": "", "dialogueText": "",
                        "characters": [], "finalPrompt": "绘制漫画", "status": "ready",
                    }),
                    revision=1,
                )
            )
            connection.execute(
                insert(continuation_image_versions).values(
                    id=str(uuid.uuid4()), continuation_page_id=page_id,
                    asset_id=source, thumbnail_asset_id=source, version=1, is_active=True,
                    dialogue_layout_json=json.dumps(dialogue) if dialogue is not None else None,
                )
            )
        return page_id

    continuation_page_id = adopt_art(2)
    response = client.post(url, json={"page": 2})
    assert response.status_code == 200
    chapter = response.get_json()
    assert chapter["pagesAdded"] == 1
    assert chapter["bookId"] != book_id
    assert repository.bootstrap(book_id=book_id)["project"]["typesettingChapterId"] == chapter["chapterId"]
    content = ContentRepository(engine)
    assert content.get_chapter_review(chapter["chapterId"])["continuation"] == {
        "sourceBookId": book_id, "projectId": project["projectId"], "episode": project["episode"],
    }
    assert "continuation" not in content.get_chapter_review(platform["chapter"]["id"])
    imported = content.list_pages(chapter_id=chapter["chapterId"])["items"]
    page_id = imported[0]["id"]
    assert chapter["pageId"] == page_id
    fields = BubbleState().to_dict()
    fields.pop("fontFamily")
    fields.pop("autoTextDirection")
    fields.update(coords=[8, 8, 52, 52], translatedText="Keep this", fontSize=17)
    document, _ = content.mutate_page_document(
        page_id=page_id, base_revision=1,
        mutations=[{"op": "create", "clientMutationId": "typesetting-text", "fields": fields}],
        idempotency_key="continuation-typesetting-style",
        page_style_defaults_patch={"fontSize": 31},
    )
    assert document["document"]["pageStyleDefaults"]["fontSize"] == 31

    repository.update_project(
        idempotency_key="typesetting-save-draft",
        project_id=project["projectId"],
        base_revision=project["revision"],
        config={**project["config"], "direction": "修改草稿"},
    )
    adopt_art(1, dialogue=[
        {"text": "新的一列从上面开始。", "box": [100, 100, 500, 900], "direction": "vertical"},
        {"text": "横排对白", "box": [530, 100, 950, 600], "direction": "horizontal"},
    ])
    chapter = {**chapter, "pendingDialoguePages": [1]}
    assert client.post(url, json={"page": 2}).get_json() == chapter
    imported = content.list_pages(chapter_id=chapter["chapterId"])["items"]
    assert [item["logicalSourcePath"] for item in imported] == ["续写-000001.png", "续写-000002.png"]
    assert imported[1]["id"] == page_id
    assert content.get_page_document(page_id)["pageStyleDefaults"]["fontSize"] == 31
    new_dialogue = content.get_page_document(imported[0]["id"])["bubbles"]
    vertical, horizontal = (bubble["payload"] for bubble in new_dialogue)
    assert (vertical["textDirection"], vertical["inlineAlign"]) == ("vertical", "start")
    assert (horizontal["textDirection"], horizontal["inlineAlign"]) == ("horizontal", "center")
    assert vertical["blockAlign"] == horizontal["blockAlign"] == DEFAULT_TEXT_STYLE["blockAlign"] == "center-center"
    storage = AssetStorageService(platform["data_root"], engine)
    image_bytes = BytesIO()
    with Image.new("RGB", (64, 64), "purple") as image:
        image.save(image_bytes, format="PNG")
    replacement = storage.publish_bytes(
        image_bytes.getvalue(), extension="png", mime_type="image/png", width=64, height=64,
    )
    with engine.begin() as connection:
        connection.execute(insert(continuation_image_versions).values(
            id=str(uuid.uuid4()), continuation_page_id=continuation_page_id,
            asset_id=replacement.id, thumbnail_asset_id=replacement.id, version=2, is_active=False,
        ))
    repository.switch_image_version(
        idempotency_key="adopt-replacement", continuation_page_id=continuation_page_id, version=2,
    )
    refreshed = client.post(url, json={"page": 2})
    assert refreshed.status_code == 200, refreshed.get_json()
    assert refreshed.get_json() == {**chapter, "pagesAdded": 0, "pagesUpdated": 1}
    summary = content.get_page_summary(page_id)
    assert summary["sourceUrl"] == f"/api/v2/assets/{replacement.id}"
    assert summary["sourceRevision"] == 2
    assert summary["documentRevision"] == summary["renderedRevision"]
    assert content.get_page_document(page_id)["bubbles"] == [
        {**bubble, "updatedRevision": summary["documentRevision"]}
        for bubble in document["document"]["bubbles"]
    ]
    rendered = storage.get_record(summary["translatedUrl"].rsplit("/", 1)[-1])
    with Image.open(storage.resolve_relative_path(rendered.relative_path)) as image:
        assert image.getpixel((0, 0))[:3] == (128, 0, 128)
    assert client.post(url, json={"page": 2}).get_json() == {**chapter, "pagesAdded": 0}
    content.mutate_page_document(
        page_id=imported[0]["id"], base_revision=imported[0]["documentRevision"],
        mutations=[{
            "op": "patch", "bubbleId": bubble["bubbleId"], "clientMutationId": bubble["bubbleId"],
            "fields": {"translatedText": bubble["payload"]["originalText"]},
        } for bubble in new_dialogue],
        idempotency_key="typesetting-place-dialogue",
    )
    assert client.post(url, json={"page": 1}).get_json()["pendingDialoguePages"] == []
    assert len(content.list_chapters(book_id)["chapters"]) == 1


def test_continuation_freezes_a_composed_page_analysis_snapshot(
    insight_platform,
) -> None:
    platform = insight_platform
    book_id = str(platform["book"]["id"])
    for index, page_id in enumerate(platform["page_ids"], start=1):
        InsightAnalysisCommandService(platform["engine"]).create_analysis_job(
            command={
                "bookId": book_id,
                "scope": "page",
                "pageIds": [page_id],
            },
            idempotency_key=f"continuation-page-analysis-{index}",
        )
        assert _run_job(platform, FakeInsightAlgorithms()) == "completed"

    derived = InsightDerivedCommandService(platform["engine"])
    for kind, template in (
        ("overview", "story_summary"),
        ("compressed_context", "default"),
        ("timeline", "default"),
    ):
        derived.create_job(
            book_id=book_id,
            kind=kind,
            template=template,
            idempotency_key=f"continuation-page-{kind}-{template}",
        )
        assert (
            _run_derived_job(
                platform,
                algorithms=FakeDerivedAlgorithms(),
            )
            == "completed"
        )

    snapshot = InsightDerivedRepository(platform["engine"]).snapshot(
        book_id=book_id
    )
    assert snapshot.source_run_id is not None
    repository = ContinuationRepository(platform["engine"])
    state = repository.bootstrap(book_id=book_id)
    assert state["ready"]
    assert state["missing"] == []
    assert state["activeRunId"] == snapshot.source_run_id

    project = repository.sync_latest(
        idempotency_key="continuation-page-snapshot-sync",
        book_id=book_id,
    )
    assert project["sourceRunId"] == snapshot.source_run_id
    assert project["config"] == {
        "pageCount": 15,
        "styleReferencePages": 3,
        "direction": "",
        "editableDialogue": True,
    }
    with platform["engine"].connect() as connection:
        stored_payload = json.loads(
            connection.execute(
                select(continuation_projects.c.payload_json).where(
                    continuation_projects.c.id == project["projectId"]
                )
            ).scalar_one()
        )
    assert stored_payload["analysisInputFingerprint"] == snapshot.fingerprint
    assert [
        value["resultId"] for value in stored_payload["analysisInputs"]
    ] == list(snapshot.result_ids)

    accepted = ContinuationCommandService(
        platform["engine"]
    ).create_script_job(
        book_id=book_id,
        idempotency_key="continuation-page-script",
    )
    with platform["engine"].connect() as connection:
        job = connection.execute(
            select(jobs).where(jobs.c.id == accepted["jobIds"][0])
        ).mappings().one()
    assert job["analysis_run_id"] == snapshot.source_run_id

    queue = JobQueueRepository(platform["engine"])
    algorithms = FakeContinuationAlgorithms()
    worker = ContinuationWorkerService(
        data_root=platform["data_root"],
        engine=platform["engine"],
        jobs=queue,
        algorithms=algorithms,
    )
    fence = queue.claim_next(worker_epoch_id=platform["epoch_id"])
    assert fence is not None
    while (step := queue.next_step(fence)) is not None:
        assert worker.handle(fence, step)["__already_published__"]
    assert queue.finish_if_complete(fence) == "completed"
    assert "第 1 页摘要" in algorithms.script_contexts[0]["bookContext"]
    assert "第 2 页摘要" in algorithms.script_contexts[0]["bookContext"]
    assert "artifacts" not in algorithms.script_contexts[0]


def test_continuation_book_can_select_an_existing_image_card_without_changing_global(insight_platform):
    from src.backend_v2.storage.platform_repositories import BookSettingMutation
    from tests_backend.v2.online_model_fixture import add_model_card

    engine = insight_platform["engine"]
    book_id = str(insight_platform["book"]["id"])
    settings = SettingsRepository(engine)
    edit_id = add_model_card(settings, "openai", "drawing-card", "imageToImage", api_key="fixture-edit")
    app, = settings.load(domains=("insight",))["settings"]
    selection = {"provider": "openai", "onlineModelId": edit_id}
    profile = {**app["payload"], "imageEdit": selection}
    settings.save_transaction(book_settings_edits=(BookSettingMutation(book_id, "insight", profile, 0),))
    saved = settings.load(domains=("insight",), book_id=book_id)
    assert saved["settings"] == [app]
    assert saved["bookSettings"][0]["payload"]["imageEdit"] == selection
    resolved = SettingsResolver(engine).resolve_insight(book_id=book_id, scope="full")
    assert resolved["imageEdit"]["model_name"] == "drawing-card"
    assert resolved["imageEdit"]["credentialVersionId"]
    drawing = SettingsResolver(engine).resolve_insight(book_id=book_id, scope="full", model_roles=("imageEdit",))
    assert set(drawing) == {"executionMode", "scope", "settingsSnapshot", "imageEdit"}
    assert drawing["imageEdit"] == resolved["imageEdit"]
    assert set(drawing["settingsSnapshot"]["providerRevisions"]) == {"insight_image_edit"}


def test_continuation_image_jobs_use_their_own_model_cards(insight_platform) -> None:
    platform = insight_platform
    engine = platform["engine"]
    book_id = str(platform["book"]["id"])
    provider = Flask("image-card-provider")
    calls = []
    output_colors = {"generations": "red", "edits": "blue"}

    @provider.post("/v1/images/<operation>")
    def image_response(operation):
        values = request.get_json() if request.is_json else request.form
        uploads = request.files.getlist("image[]")
        calls.append((operation, request.headers.get("Authorization"), values["model"],
                      [upload.read() for upload in uploads]))
        with Image.new("RGB", (48, 32), output_colors[operation]) as image, BytesIO() as output:
            image.save(output, "PNG")
            return {"data": [{"b64_json": base64.b64encode(output.getvalue()).decode()}]}

    server = make_server("127.0.0.1", 0, provider)
    server_thread = threading.Thread(target=server.serve_forever, daemon=True)
    server_thread.start()
    try:
        from tests_backend.v2.online_model_fixture import add_model_card

        address = f"http://127.0.0.1:{server.server_port}/v1"
        settings = SettingsRepository(engine)
        gen_id = add_model_card(settings, "openai", "same-image-model", "textToImage",
                                base_url=address, api_key="fixture-generate")
        edit_id = add_model_card(settings, "openai", "same-image-model", "imageToImage",
                                 base_url=address, api_key="fixture-edit")
        insight, = settings.load(domains=("insight",))["settings"]
        insight["payload"].update(imageGen={"provider": gen_id}, imageEdit={"provider": edit_id})
        settings.save_transaction(settings=(SettingMutation("insight", insight["payload"], insight["revision"]),))
        InsightAnalysisCommandService(engine).create_analysis_job(
            command={"bookId": book_id, "scope": "full"}, idempotency_key="image-card-analysis",
        )
        assert _run_job(platform, FakeInsightAlgorithms()) == "completed"
        repository = ContinuationRepository(engine)
        project = repository.sync_latest(book_id=book_id, idempotency_key="image-card-project")
        character = repository.create_character(
            project_id=project["projectId"], name="主角", aliases=["saber"], enabled=True, payload={},
            idempotency_key="image-card-character",
        )
        forms = [
            repository.create_form(
                character_id=character["characterId"], name=name, payload={},
                idempotency_key=f"image-card-form-{index}",
            )
            for index, name in enumerate(("文生图形态", "图生图形态"))
        ]
        app = Flask("image-card-worker-test")
        app.register_blueprint(create_insight_blueprint(
            engine=engine, data_root=platform["data_root"], profile=LOCAL_PROFILE,
        ))
        client = app.test_client()
        with Image.new("RGB", (32, 24), "green") as source, BytesIO() as reference:
            source.save(reference, "PNG")
            reference.seek(0)
            bound = client.post(
                f"/api/v2/insight/continuation/forms/{forms[1]['formId']}/reference",
                data={"baseRevision": forms[1]["revision"], "file": (reference, "reference.png")},
                headers={"Idempotency-Key": "image-card-reference"},
            )
        assert bound.status_code == 200, bound.get_data(as_text=True)

        def submit(body, key):
            accepted = client.post(
                f"/api/v2/insight/books/{book_id}/continuation/jobs",
                json=body,
                headers={"Idempotency-Key": key},
            )
            assert accepted.status_code == 202, accepted.get_data(as_text=True)
            return accepted.get_json()["jobIds"][0]

        sheet_commands = [{"kind": "character_sheet", "formId": form["formId"]} for form in forms]
        queued = [submit(command, f"image-card-task-{index}") for index, command in enumerate(sheet_commands)]
        catalog, = settings.load(domains=("online_models",))["settings"]
        connection = next(card["connection"] for card in catalog["payload"]["models"] if card["id"] == gen_id)
        connection["id"] = new_connection_id = str(uuid.uuid4())
        settings.save_transaction(
            settings=(SettingMutation("online_models", catalog["payload"], catalog["revision"]),),
            credentials_edits=(CredentialEdit("online_model_connection", new_connection_id,
                                             {"api_key": "fixture-new-generate"}, 0),),
        )
        queue = JobQueueRepository(engine)
        worker = ContinuationWorkerService(data_root=platform["data_root"], engine=engine, jobs=queue)
        planning_worker = ContinuationWorkerService(
            data_root=platform["data_root"], engine=engine, jobs=queue, algorithms=FakeContinuationAlgorithms(),
        )
        loop = JobWorkerLoop(queue, worker_epoch_id=platform["epoch_id"], handlers={
            "continuation_generate_character_sheet": worker.handle,
            "continuation_generate_image": worker.handle,
            "continuation_generate_script": planning_worker.handle,
            "continuation_generate_page": planning_worker.handle,
        })

        def run_jobs(ids):
            for job_id in ids:
                fence = queue.claim_next(worker_epoch_id=platform["epoch_id"])
                assert fence is not None and fence.job_id == job_id
                loop._run_attempt(fence, threading.Event())
                job = queue.get_job(job_id)
                assert job["status"] == "completed", job

        run_jobs(queued)
        run_jobs([submit(command, f"image-card-repeat-{index}") for index, command in enumerate(sheet_commands)])
        assert [(operation, key, model, len(files)) for operation, key, model, files in calls] == [
            ("generations", "Bearer fixture-generate", "same-image-model", 0),
            ("edits", "Bearer fixture-edit", "same-image-model", 1),
            ("generations", "Bearer fixture-new-generate", "same-image-model", 0),
            ("edits", "Bearer fixture-edit", "same-image-model", 1),
        ]
        for _, _, _, files in (calls[1], calls[3]):
            with Image.open(BytesIO(files[0])) as image:
                assert image.size == (32, 24)
                assert image.getpixel((0, 0))[:3] == (0, 128, 0)
        storage = AssetStorageService(platform["data_root"], engine)
        published = {row["formId"]: row for row in repository.list_forms(project_id=project["projectId"])["items"]}
        for form, color in zip(forms, ((255, 0, 0), (0, 0, 255)), strict=True):
            versions = published[form["formId"]]["imageVersions"]
            assert len(versions) == 2
            for version in versions:
                record = storage.get_record(version["assetId"])
                with Image.open(storage.resolve_relative_path(record.relative_path)) as image:
                    assert image.size == (48, 32)
                    assert image.getpixel((0, 0))[:3] == color

        run_jobs([submit({"kind": "script"}, "image-card-script")])
        run_jobs([submit({"kind": "pages", "ordinals": [1]}, "image-card-pages")])
        run_jobs([submit({"kind": "images", "ordinals": [1]}, "image-card-page-image")])
        assert len(calls) == 5
        operation, key, model, page_references = calls[-1]
        assert (operation, key, model) == ("edits", "Bearer fixture-edit", "same-image-model")
        assert len(page_references) == len(platform["page_ids"]) + 1
        with Image.open(BytesIO(page_references[-1])) as image:
            assert image.size == (32, 24)
            assert image.getpixel((0, 0))[:3] == (0, 128, 0)
        page_version, = repository.bootstrap(book_id=book_id)["project"]["pages"][0]["imageVersions"]
        record = storage.get_record(page_version["assetId"])
        with Image.open(storage.resolve_relative_path(record.relative_path)) as image:
            assert image.getpixel((0, 0))[:3] == (0, 0, 255)
    finally:
        server.shutdown()
        server_thread.join()
        server.server_close()


def test_continuation_reference_crop_rounds_inside_the_source():
    from src.backend_v2.insight.continuation_references import crop_character_reference

    source = BytesIO()
    with Image.new("RGB", (80, 40), "white") as image:
        image.putpixel((79, 39), (40, 80, 120))
        image.save(source, format="PNG")
    with Image.open(BytesIO(crop_character_reference(source.getvalue(), [999, 999.5, 1000, 1000]))) as crop:
        assert crop.size == (1, 1)
        assert crop.getpixel((0, 0)) == (40, 80, 120)


def test_continuation_finds_and_freezes_character_references(insight_platform, monkeypatch):
    from src.backend_v2.insight.continuation_references import match_cast_names

    assert not match_cast_names(["花子"], {"山田花子": [], "岩井花子": []})
    platform = insight_platform
    engine = platform["engine"]
    book_id = str(platform["book"]["id"])
    InsightAnalysisCommandService(engine).create_analysis_job(
        command={"bookId": book_id, "scope": "full"}, idempotency_key="reference-analysis",
    )
    assert _run_job(platform, FakeInsightAlgorithms()) == "completed"
    repository = ContinuationRepository(engine)
    project = repository.sync_latest(book_id=book_id, idempotency_key="reference-project")
    character = repository.create_character(
        project_id=project["projectId"], name="中野三玖", aliases=[], enabled=True,
        payload={"description": "长发，戴耳机。"}, idempotency_key="reference-character",
    )
    class ShortNamedCast(FakeContinuationAlgorithms):
        def generate_page(self, **kwargs):
            return {**super().generate_page(**kwargs), "characters": ["三玖"]}

    commands = ContinuationCommandService(engine)
    queue = JobQueueRepository(engine)
    algorithms = ShortNamedCast()
    worker = ContinuationWorkerService(
        data_root=platform["data_root"], engine=engine, jobs=queue, algorithms=algorithms,
    )

    def finish():
        fence = queue.claim_next(worker_epoch_id=platform["epoch_id"])
        assert fence is not None
        result = {}
        while (step := queue.next_step(fence)) is not None:
            result = worker.handle(fence, step)
        assert queue.finish_if_complete(fence) == "completed"
        return result

    commands.create_script_job(book_id=book_id, idempotency_key="reference-script")
    finish()
    commands.create_pages_job(book_id=book_id, ordinals=[1, 2], idempotency_key="reference-plan")
    finish()

    def pick(*, images, page_numbers, characters, scene, config):
        assert len(images) == len(platform["page_ids"])
        assert characters == ["中野三玖"]
        assert scene["story"] == ["第 1 页剧情", "第 2 页剧情"]
        assert scene["characterDescriptions"] == {"中野三玖": "长发，戴耳机。"}
        return [{
            "name": "中野三玖", "pageNumber": page_numbers[0], "box": [0, 0, 500, 500],
            "appearance": "蓝色外套",
        }]

    monkeypatch.setattr("src.backend_v2.insight.continuation.find_character_regions", pick)
    commands.create_reference_job(book_id=book_id, idempotency_key="find-references")
    assert finish()["references"] == [{"name": "中野三玖", "sourcePage": 1}]
    form, = repository.list_forms(project_id=project["projectId"])["items"]
    assert form["payload"]["description"] == "蓝色外套"
    storage = AssetStorageService(platform["data_root"], engine)
    reference = storage.get_record(form["referenceAssetId"])
    next_form = repository.create_form(
        idempotency_key="reference-next-form", character_id=character["characterId"],
        name="雨衣", payload={},
    )
    content_bytes = BytesIO()
    with Image.new("RGB", (64, 64), "green") as image:
        image.save(content_bytes, format="PNG")
    second_image = storage.publish_bytes(
        content_bytes.getvalue(), extension="png", mime_type="image/png", width=64, height=64,
    )
    next_form = repository.bind_form_reference(
        idempotency_key="reference-next-form-image", form_id=next_form["formId"],
        base_revision=next_form["revision"], asset_id=second_image.id,
        thumbnail_asset_id=second_image.id, content_checksum=second_image.checksum,
    )
    page, _second_page = repository.bootstrap(book_id=book_id)["project"]["pages"]
    updated = repository.update_page(
        idempotency_key="reference-page-selection", page_id=page["continuationPageId"],
        base_revision=page["revision"],
        payload={
            **page["payload"],
            "characterFormIds": {character["characterId"]: next_form["formId"]},
            "continuityText": "三玖的错认发型",
            "finalPrompt": "三玖的过时服装",
            "drawingNotes": "把雨伞放在前景。",
        },
    )
    assert updated["castReferences"][0]["activeFormId"] == next_form["formId"]
    commands.create_images_job(book_id=book_id, ordinals=[1, 2], idempotency_key="reference-image")
    disabled = repository.update_form(
        idempotency_key="reference-disable-after-queue", form_id=next_form["formId"],
        base_revision=next_form["revision"], name=next_form["name"], payload={"enabled": False},
    )
    finish()
    assert algorithms.image_reference_paths[0][-1] == storage.resolve_relative_path(second_image.relative_path)
    assert algorithms.image_reference_paths[1][-1] == storage.resolve_relative_path(reference.relative_path)
    assert "中野三玖的造型「雨衣」" in algorithms.image_prompts[0]
    assert "分镜名：三玖" in algorithms.image_prompts[0]
    assert "把雨伞放在前景" in algorithms.image_prompts[0]
    assert "错认发型" not in algorithms.image_prompts[0]
    assert "过时服装" not in algorithms.image_prompts[0]
    page = repository.bootstrap(book_id=book_id)["project"]["pages"][0]
    assert page["castReferences"][0]["activeFormId"] == form["formId"]
    with pytest.raises(InsightConflict, match="已有参考图"):
        commands.create_reference_job(book_id=book_id, idempotency_key="preserve-bound-reference")

    # Historical inputs must survive both replacing a reference and clearing the job log.
    assert page["imageVersions"][0]["referenceAssetIds"][-1] == second_image.id
    repository.bind_form_reference(
        form_id=disabled["formId"], base_revision=disabled["revision"], idempotency_key="unbind-old-crop",
        asset_id=None, thumbnail_asset_id=None,
    )
    queue.clear_history()
    assert storage.collect_garbage(asset_ids={second_image.id}, grace_seconds=0).marked == 0
    repository.clear(book_id=book_id, idempotency_key="clear-frozen-references")
    assert storage.collect_garbage(asset_ids={second_image.id}, grace_seconds=0).marked == 1


def test_continuation_character_forms_and_sheet_are_versioned(
    insight_platform,
) -> None:
    platform = insight_platform
    InsightAnalysisCommandService(platform["engine"]).create_analysis_job(
        command={
            "bookId": str(platform["book"]["id"]),
            "scope": "full",
        },
        idempotency_key="form-analysis",
    )
    assert _run_job(platform, FakeInsightAlgorithms()) == "completed"
    repository = ContinuationRepository(platform["engine"])
    project = repository.sync_latest(
        idempotency_key="continuation-form-sync",
        book_id=str(platform["book"]["id"])
    )
    assert repository.sync_latest(
        idempotency_key="continuation-form-sync",
        book_id=str(platform["book"]["id"]),
    ) == project
    character = repository.create_character(
        idempotency_key="continuation-character-create",
        project_id=project["projectId"],
        name="Alter",
        aliases=["黑化"],
        enabled=True,
        payload={"description": "盔甲形态"},
    )
    assert repository.create_character(
        idempotency_key="continuation-character-create",
        project_id=project["projectId"],
        name="Alter",
        aliases=["黑化"],
        enabled=True,
        payload={"description": "盔甲形态"},
    ) == character
    form = repository.create_form(
        idempotency_key="continuation-form-create-combat",
        character_id=character["characterId"],
        name="战斗服",
        payload={"colors": ["black", "red"]},
    )
    assert repository.create_form(
        idempotency_key="continuation-form-create-combat",
        character_id=character["characterId"],
        name="战斗服",
        payload={"colors": ["black", "red"]},
    ) == form
    casual_form = repository.create_form(
        idempotency_key="continuation-form-create-casual",
        character_id=character["characterId"],
        name="常服",
        payload={"colors": ["white"]},
    )
    with platform["engine"].connect() as connection:
        reference_asset_id = str(
            connection.execute(
                select(page_assets.c.asset_id).where(
                    page_assets.c.page_id == platform["page_ids"][0],
                    page_assets.c.role == "source",
                )
            ).scalar_one()
        )
        reference_thumbnail_id = str(
            connection.execute(
                select(page_assets.c.asset_id).where(
                    page_assets.c.page_id == platform["page_ids"][0],
                    page_assets.c.role == "thumbnail_source",
                )
            ).scalar_one()
        )
        reference_checksum = str(
            connection.execute(
                select(assets.c.checksum).where(
                    assets.c.id == reference_asset_id
                )
            ).scalar_one()
        )
    form = repository.bind_form_reference(
        idempotency_key="continuation-form-bind-reference",
        form_id=form["formId"],
        base_revision=form["revision"],
        asset_id=reference_asset_id,
        thumbnail_asset_id=reference_thumbnail_id,
        content_checksum=reference_checksum,
    )
    assert repository.bind_form_reference(
        idempotency_key="continuation-form-bind-reference",
        form_id=form["formId"],
        base_revision=1,
        asset_id=reference_asset_id,
        thumbnail_asset_id=reference_thumbnail_id,
        content_checksum=reference_checksum,
    ) == form
    assert repository.replay_form_reference_upload(
        idempotency_key="continuation-form-bind-reference",
        form_id=form["formId"],
        base_revision=1,
        content_checksum=reference_checksum,
    ) == form
    project = repository.set_project_references(
        idempotency_key="continuation-project-references",
        project_id=project["projectId"],
        base_revision=project["revision"],
        asset_ids=[reference_asset_id],
    )
    assert repository.set_project_references(
        idempotency_key="continuation-project-references",
        project_id=project["projectId"],
        base_revision=1,
        asset_ids=[reference_asset_id],
    ) == project
    assert project["referenceAssets"][0]["thumbnailUrl"].endswith(
        reference_thumbnail_id
    )
    commands = ContinuationCommandService(platform["engine"])
    accepted = commands.create_character_sheet_job(
        book_id=str(platform["book"]["id"]),
        form_id=form["formId"],
        idempotency_key="character-sheet",
    )
    queue = JobQueueRepository(platform["engine"])
    worker = ContinuationWorkerService(
        data_root=platform["data_root"],
        engine=platform["engine"],
        jobs=queue,
        algorithms=FakeContinuationAlgorithms(),
    )
    fence = queue.claim_next(worker_epoch_id=platform["epoch_id"])
    assert fence is not None
    while (step := queue.next_step(fence)) is not None:
        assert worker.handle(fence, step)["__already_published__"]
    assert queue.finish_if_complete(fence) == "completed"
    form_list_statements: list[str] = []

    def record_form_list_statement(
        _connection,
        _cursor,
        statement: str,
        _parameters,
        _context,
        _executemany,
    ) -> None:
        form_list_statements.append(statement.upper())

    event.listen(
        platform["engine"],
        "before_cursor_execute",
        record_form_list_statement,
    )
    try:
        listed_forms = repository.list_forms(
            project_id=project["projectId"]
        )["items"]
    finally:
        event.remove(
            platform["engine"],
            "before_cursor_execute",
            record_form_list_statement,
        )
    assert sum(
        "FROM CONTINUATION_FORM_IMAGE_VERSIONS" in statement
        for statement in form_list_statements
    ) == 1
    generated = next(
        item for item in listed_forms if item["formId"] == form["formId"]
    )
    assert generated["imageVersions"][0]["thumbnailUrl"]
    sheet_step = queue.get_job(accepted["jobIds"][0])["items"][0]["steps"][0]
    assert sheet_step["checkpoint"]["assetId"] == generated["imageVersions"][0]["assetId"]
    adopted = repository.adopt_form_image(
        idempotency_key="continuation-form-adopt-image",
        form_id=form["formId"],
        version=1,
        base_revision=generated["revision"],
    )
    assert repository.adopt_form_image(
        idempotency_key="continuation-form-adopt-image",
        form_id=form["formId"],
        version=1,
        base_revision=generated["revision"],
    ) == adopted
    assert commands.create_character_sheet_job(
        book_id=str(platform["book"]["id"]),
        form_id=form["formId"],
        idempotency_key="character-sheet",
    ) == accepted
    assert adopted["version"] == 1
    with platform["engine"].connect() as connection:
        assert connection.execute(
            select(continuation_form_image_versions.c.is_adopted)
        ).scalar_one()
        job = connection.execute(
            select(jobs).where(jobs.c.id == accepted["jobIds"][0])
        ).mappings().one()
        assert job["continuation_project_id"] == project["projectId"]
        assert job["analysis_run_id"] == project["sourceRunId"]

    character_update_input = {
        "idempotency_key": "continuation-character-update",
        "character_id": character["characterId"],
        "base_revision": 1,
        "name": "Alter",
        "aliases": ["黑化", "另一面"],
        "enabled": False,
        "payload": {"description": "更新后的盔甲形态"},
    }
    updated_character = repository.update_character(**character_update_input)
    assert repository.update_character(**character_update_input) == updated_character

    form_update_input = {
        "idempotency_key": "continuation-form-update",
        "form_id": form["formId"],
        "base_revision": adopted["revision"],
        "name": "决战服",
        "payload": {"colors": ["black", "gold"]},
    }
    updated_form = repository.update_form(**form_update_input)
    assert repository.update_form(**form_update_input) == updated_form

    form_delete_input = {
        "idempotency_key": "continuation-form-delete",
        "form_id": casual_form["formId"],
        "base_revision": casual_form["revision"],
    }
    repository.delete_form(**form_delete_input)
    repository.delete_form(**form_delete_input)

    character_delete_input = {
        "idempotency_key": "continuation-character-delete",
        "character_id": character["characterId"],
        "base_revision": updated_character["revision"],
    }
    repository.delete_character(**character_delete_input)
    repository.delete_character(**character_delete_input)

    clear_input = {
        "idempotency_key": "continuation-project-clear",
        "book_id": str(platform["book"]["id"]),
    }
    repository.clear(**clear_input)
    repository.clear(**clear_input)


@pytest.mark.parametrize("scope", ("full", "incremental"))
def test_insight_export_job_freezes_run_and_builds_backend_zip(
    insight_platform,
    scope: str,
) -> None:
    platform = insight_platform
    InsightAnalysisCommandService(platform["engine"]).create_analysis_job(
        command={
            "bookId": str(platform["book"]["id"]),
            "scope": scope,
        },
        idempotency_key="export-analysis",
    )
    assert _run_job(platform, FakeInsightAlgorithms()) == "completed"
    content = ContentRepository(platform["engine"])
    chapter = content.list_chapters(str(platform["book"]["id"]))[
        "chapters"
    ][0]
    content.reorder_pages(
        chapter_id=str(chapter["id"]),
        ordered_ids=list(reversed(platform["page_ids"])),
        base_revision=int(chapter["pageOrderRevision"]),
    )
    export_commands = InsightExportCommandService(platform["engine"])
    accepted = export_commands.create_export_job(
        book_id=str(platform["book"]["id"]),
        idempotency_key="insight-export",
    )
    queue = JobQueueRepository(platform["engine"])
    worker = InsightExportWorkerService(
        data_root=platform["data_root"],
        engine=platform["engine"],
        jobs=queue,
    )
    fence = queue.claim_next(worker_epoch_id=platform["epoch_id"])
    assert fence is not None
    while (step := queue.next_step(fence)) is not None:
        assert worker.handle(fence, step)["__already_published__"]
    assert queue.finish_if_complete(fence) == "completed"
    detail = queue.get_job(str(accepted["jobIds"][0]))
    artifact_id = detail["artifacts"][0]["assetId"]
    with platform["engine"].connect() as connection:
        relative_path = connection.execute(
            select(assets.c.relative_path).where(assets.c.id == artifact_id)
        ).scalar_one()
    path = platform["data_root"] / str(relative_path)
    with zipfile.ZipFile(path) as archive:
        assert {
            "manifest.json",
            "pages.json",
            "layers.json",
            "timeline.json",
            "report.md",
        }.issubset(archive.namelist())
        exported_pages = json.loads(archive.read("pages.json"))
    assert [page["pageId"] for page in exported_pages] == list(
        reversed(platform["page_ids"])
    )
    assert [page["pageNumber"] for page in exported_pages] == [1, 2]
    assert [
        page["analysis"]["page_number_snapshot"]
        for page in exported_pages
    ] == [2, 1]
    with platform["engine"].begin() as connection:
        connection.execute(
            delete(analysis_heads).where(
                analysis_heads.c.book_id == platform["book"]["id"],
                analysis_heads.c.page_id.is_(None),
            )
        )
    assert export_commands.create_export_job(
        book_id=str(platform["book"]["id"]),
        idempotency_key="insight-export",
    ) == accepted
    with pytest.raises(InsightNotFound, match="已发布"):
        export_commands.create_export_job(
            book_id=str(platform["book"]["id"]),
            idempotency_key="insight-export-after-head-removed",
        )


def test_insight_export_admission_rejects_a_raced_analysis_head(
    insight_platform,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    platform = insight_platform
    InsightAnalysisCommandService(platform["engine"]).create_analysis_job(
        command={
            "bookId": str(platform["book"]["id"]),
            "scope": "full",
        },
        idempotency_key="export-race-analysis",
    )
    assert _run_job(platform, FakeInsightAlgorithms()) == "completed"

    export_commands = InsightExportCommandService(platform["engine"])
    create_batch = export_commands.jobs.create_batch

    def create_batch_after_head_removal(**kwargs):
        with platform["engine"].begin() as connection:
            connection.execute(
                delete(analysis_heads).where(
                    analysis_heads.c.book_id == platform["book"]["id"],
                    analysis_heads.c.page_id.is_(None),
                )
            )
        return create_batch(**kwargs)

    monkeypatch.setattr(
        export_commands.jobs,
        "create_batch",
        create_batch_after_head_removal,
    )

    with pytest.raises(InsightConflict, match="changed before export admission"):
        export_commands.create_export_job(
            book_id=str(platform["book"]["id"]),
            idempotency_key="insight-export-raced-head",
        )

    with platform["engine"].connect() as connection:
        assert connection.execute(
            select(jobs.c.id).where(jobs.c.kind == "insight_export")
        ).scalar_one_or_none() is None


def _transient_qa_payload(book_id: str) -> dict[str, object]:
    return {
        "bookId": book_id,
        "sourceRunId": None,
        "question": "发生了什么？",
        "mode": "global",
        "keywords": [],
        "queryVariants": ["发生了什么"],
        "candidateLimit": 6,
        "useParentChild": False,
        "vectorGeneration": 0,
        "dependencyFingerprint": "fingerprint",
        "config": {},
    }


def test_transient_request_connection_touch_prevents_stale_pruning(
    insight_platform,
) -> None:
    platform = insight_platform
    repository = TransientRequestRepository(platform["engine"])
    book_id = str(platform["book"]["id"])
    request_id, connection_token = repository.create_vector_query(
        book_id=book_id,
        request_payload=_transient_qa_payload(book_id),
    )
    with platform["engine"].begin() as connection:
        connection.execute(
            update(transient_requests)
            .where(transient_requests.c.id == request_id)
            .values(updated_at=utcnow() - timedelta(seconds=600))
        )

    assert repository.touch_connection(
        request_id=request_id,
        connection_token=connection_token,
    )
    assert repository.prune(older_than_seconds=300) == 0
    repository.close(
        request_id=request_id,
        connection_token=connection_token,
    )


def test_transient_request_prunes_abandoned_active_connection(
    insight_platform,
) -> None:
    platform = insight_platform
    repository = TransientRequestRepository(platform["engine"])
    book_id = str(platform["book"]["id"])
    request_id, connection_token = repository.create_vector_query(
        book_id=book_id,
        request_payload=_transient_qa_payload(book_id),
    )
    with platform["engine"].begin() as connection:
        connection.execute(
            update(transient_requests)
            .where(transient_requests.c.id == request_id)
            .values(updated_at=utcnow() - timedelta(seconds=600))
        )

    assert repository.prune(older_than_seconds=300) == 1
    with pytest.raises(QAFenced, match="no longer exists"):
        repository.poll(
            request_id=request_id,
            connection_token=connection_token,
        )


def test_qa_vector_query_is_connection_bound_and_worker_owned(
    insight_platform,
) -> None:
    platform = insight_platform
    InsightAnalysisCommandService(platform["engine"]).create_analysis_job(
        command={
            "bookId": str(platform["book"]["id"]),
            "scope": "full",
        },
        idempotency_key="qa-analysis",
    )
    assert _run_job(platform, FakeInsightAlgorithms()) == "completed"
    commands = InsightQACommandService(platform["engine"])
    handle = commands.create(
        book_id=str(platform["book"]["id"]),
        command={
            "question": "主角为什么继续前进？",
            "mode": "exact",
            "topK": 5,
            "useReasoning": True,
        },
    )
    with pytest.raises(QAConflict):
        commands.create(
            book_id=str(platform["book"]["id"]),
            command={"question": "第二个问题", "mode": "exact"},
        )
    requests = TransientRequestRepository(platform["engine"])
    worker = InsightQAWorkerService(
        data_root=platform["data_root"],
        engine=platform["engine"],
        worker_epoch_id=platform["epoch_id"],
        repository=requests,
        algorithms=FakeQARetrievalAlgorithms(),
    )
    worker._query_chroma = lambda **_kwargs: [
        {
            "id": "page-result",
            "type": "page",
            "pageId": platform["page_ids"][0],
            "pageNumber": 1,
            "document": "主角决定继续前进",
            "vectorScore": 0.9,
            "hybridScore": 0.92,
        }
    ]
    assert worker.run_one()
    state = requests.poll(
        request_id=handle.request_id,
        connection_token=handle.connection_token,
    )
    assert state["status"] == "completed"
    result = requests.consume(
        request_id=handle.request_id,
        connection_token=handle.connection_token,
    )
    assert result["candidates"][0]["pageId"] == platform["page_ids"][0]
    requests.close(
        request_id=handle.request_id,
        connection_token=handle.connection_token,
    )
    with platform["engine"].connect() as connection:
        assert connection.execute(
            select(transient_requests.c.id)
        ).scalar_one_or_none() is None

    cancelled = commands.create(
        book_id=str(platform["book"]["id"]),
        command={"question": "取消这个问题", "mode": "exact"},
    )
    requests.close(
        request_id=cancelled.request_id,
        connection_token=cancelled.connection_token,
    )
    assert not worker.run_one()
    assert requests.poll(
        request_id=cancelled.request_id,
        connection_token=cancelled.connection_token,
    )["status"] == "cancelled"
    requests.close(
        request_id=cancelled.request_id,
        connection_token=cancelled.connection_token,
    )


@pytest.mark.parametrize(
    "command",
    [
        {"question": "问题", "topK": "5"},
        {"question": "问题", "threshold": "0.5"},
        {"question": "问题", "threshold": float("nan")},
        {"question": "问题", "useParentChild": "false"},
        {"question": "问题", "useReasoning": 1},
        {"question": "问题", "useReranker": 0},
    ],
)
def test_qa_command_rejects_coerced_scalar_options(
    insight_platform,
    command,
) -> None:
    with pytest.raises(ValueError):
        InsightQACommandService(insight_platform["engine"]).create(
            book_id=str(insight_platform["book"]["id"]),
            command=command,
        )


@pytest.mark.parametrize("command,roles", [
    ({"mode": "global", "question": "主题是什么？"}, {"chat"}),
    ({"mode": "exact", "question": "第 2 页发生了什么？"}, {"chat"}),
    ({"mode": "exact", "question": "围巾", "useReranker": False}, {"chat", "embedding"}),
    ({"mode": "exact", "question": "围巾"}, {"chat", "embedding", "reranker"}),
])
def test_qa_only_resolves_the_models_used_by_its_retrieval_path(insight_platform, command, roles, monkeypatch):
    qa = InsightQACommandService(insight_platform["engine"])
    monkeypatch.setattr(qa.derived, "snapshot", lambda **kw: type("Snapshot", (), {
        "source_run_id": None, "fingerprint": "fingerprint",
    })())
    monkeypatch.setattr(qa.derived, "vector_status", lambda frozen: {"available": True, "generation": 1})
    monkeypatch.setattr(qa.repository, "create_vector_query", lambda **kw: ("request", "token"))
    handle = qa.create(book_id=insight_platform["book"]["id"], command=command)
    assert set(handle.config).intersection({"vlm", "chat", "embedding", "reranker", "imageGen", "imageEdit"}) == roles


def test_qa_command_has_no_arbitrary_question_or_top_k_limit(
    insight_platform,
    monkeypatch,
) -> None:
    captured: dict[str, object] = {}
    service = InsightQACommandService(insight_platform["engine"])

    class Snapshot:
        source_run_id = None
        fingerprint = "fingerprint"

    monkeypatch.setattr(
        service.derived,
        "snapshot",
        lambda **_kwargs: Snapshot(),
    )
    monkeypatch.setattr(
        service.derived,
        "vector_status",
        lambda snapshot: {"available": True, "generation": 1},
    )

    def create_vector_query(**kwargs):
        captured.update(kwargs)
        return "request-id", "connection-token"

    monkeypatch.setattr(
        service.repository,
        "create_vector_query",
        create_vector_query,
    )
    question = "问" * 4001

    handle = service.create(
        book_id=str(insight_platform["book"]["id"]),
        command={"question": question, "topK": 21},
    )

    assert handle.options["topK"] == 21
    assert captured["request_payload"]["candidateLimit"] == 126
    assert captured["request_payload"]["question"] == question


def test_qa_retrieval_result_rejects_malformed_candidates() -> None:
    with pytest.raises(QAConflict, match="hybridScore"):
        validate_retrieval_candidates(
            {
                "mode": "exact",
                "candidates": [
                    {
                        "id": "page-1",
                        "type": "page",
                        "pageId": "page-1",
                        "pageNumber": 1,
                        "document": "正文",
                        "hybridScore": "0.9",
                    }
                ],
            }
        )

    valid = {
        "id": "page-1",
        "type": "page",
        "pageId": "page-1",
        "pageNumber": 1,
        "document": "正文",
        "hybridScore": 0.9,
    }
    with pytest.raises(QAConflict, match="fields"):
        validate_retrieval_candidates(
            {
                "mode": "exact",
                "candidates": [{**valid, "legacyScore": 0.9}],
            }
        )
    with pytest.raises(QAConflict, match="parent context"):
        validate_retrieval_candidates(
            {
                "mode": "exact",
                "candidates": [
                    {
                        **valid,
                        "parentContext": [
                            {"layerIndex": "1", "content": {"summary": "父级"}}
                        ],
                    }
                ],
            }
        )


def test_qa_citation_keeps_complete_current_excerpt() -> None:
    document = "引用内容" * 300
    citations = citations_for(
        [
            {
                "id": "page-1",
                "type": "page",
                "pageId": "page-1",
                "pageNumber": 1,
                "document": document,
                "hybridScore": 0.9,
            }
        ]
    )

    assert citations[0]["excerpt"] == document


def test_qa_accepts_page_scoped_snapshot_after_vector_rebuild(
    insight_platform,
) -> None:
    platform = insight_platform
    for index, page_id in enumerate(platform["page_ids"], start=1):
        InsightAnalysisCommandService(platform["engine"]).create_analysis_job(
            command={
                "bookId": str(platform["book"]["id"]),
                "scope": "page",
                "pageIds": [page_id],
            },
            idempotency_key=f"qa-page-analysis-{index}",
        )
        assert _run_job(platform, FakeInsightAlgorithms()) == "completed"

    snapshot = InsightDerivedRepository(platform["engine"]).snapshot(
        book_id=str(platform["book"]["id"]),
    )
    assert snapshot.source_run_id is not None
    InsightDerivedCommandService(platform["engine"]).create_job(
        book_id=str(platform["book"]["id"]),
        kind="vector",
        template="default",
        idempotency_key="qa-page-vector",
    )
    assert (
        _run_derived_job(
            platform,
            algorithms=FakeDerivedAlgorithms(),
            vector_store=FakeVectorStore(),
        )
        == "completed"
    )

    handle = InsightQACommandService(platform["engine"]).create(
        book_id=str(platform["book"]["id"]),
        command={
            "question": "逐页结果能否用于问答？",
            "mode": "exact",
            "useParentChild": True,
        },
    )
    with platform["engine"].connect() as connection:
        request_payload = json.loads(
            connection.execute(
                select(transient_requests.c.request_json).where(
                    transient_requests.c.id == handle.request_id
                )
            ).scalar_one()
        )
    assert request_payload["sourceRunId"] == snapshot.source_run_id
    TransientRequestRepository(platform["engine"]).close(
        request_id=handle.request_id,
        connection_token=handle.connection_token,
    )


def test_exact_qa_page_number_uses_the_snapshot_without_search_or_reranking(insight_platform):
    platform = insight_platform
    engine = platform["engine"]
    book = platform["book"]["id"]
    InsightAnalysisCommandService(engine).create_analysis_job(
        command={"bookId": book, "scope": "full"}, idempotency_key="qa-direct-pages",
    )
    assert _run_job(platform, FakeInsightAlgorithms()) == "completed"
    requests = TransientRequestRepository(engine)
    worker = InsightQAWorkerService(
        data_root=platform["data_root"], engine=engine,
        worker_epoch_id=platform["epoch_id"], repository=requests,
    )
    for question, expected in [("第 2 页发生了什么？", [2]), ("对比第1页和第2页", [1, 2]), ("第99页", [])]:
        handle = InsightQACommandService(engine).create(
            book_id=book, command={"question": question, "mode": "exact", "useParentChild": True},
        )
        assert handle.options["useReranker"] is False
        assert worker.run_one()
        result = requests.consume(request_id=handle.request_id, connection_token=handle.connection_token)
        candidates = validate_retrieval_candidates(result)
        assert [row["pageNumber"] for row in candidates] == expected
        if expected:
            assert "第 1 页摘要" in candidates[-1]["adjacentPages"]["1"]
        requests.close(request_id=handle.request_id, connection_token=handle.connection_token)


def test_global_qa_reads_book_context_without_logging_its_contents(
    insight_platform, monkeypatch,
) -> None:
    logged = []
    monkeypatch.setattr("src.backend_v2.insight.qa.log_result", logged.append)
    platform = insight_platform
    InsightAnalysisCommandService(platform["engine"]).create_analysis_job(
        command={
            "bookId": str(platform["book"]["id"]),
            "scope": "full",
        },
        idempotency_key="qa-global-analysis",
    )
    assert _run_job(platform, FakeInsightAlgorithms()) == "completed"

    commands = InsightQACommandService(platform["engine"])
    handle = commands.create(
        book_id=str(platform["book"]["id"]),
        command={"question": "全局发生了什么？", "mode": "global"},
    )
    requests = TransientRequestRepository(platform["engine"])
    worker = InsightQAWorkerService(
        data_root=platform["data_root"],
        engine=platform["engine"],
        worker_epoch_id=platform["epoch_id"],
        repository=requests,
        algorithms=FakeQARetrievalAlgorithms(),
    )

    assert worker.run_one()
    result = requests.consume(
        request_id=handle.request_id,
        connection_token=handle.connection_token,
    )
    assert result["mode"] == "global"
    assert [candidate["id"] for candidate in result["candidates"]] == ["compressed_context:default"]
    assert "第 1 页摘要" in result["candidates"][0]["document"]
    assert len(logged) == 1 and "tokens" in logged[0] and "第 1 页摘要" not in logged[0]
    requests.close(
        request_id=handle.request_id,
        connection_token=handle.connection_token,
    )


def test_partial_analysis_can_rebuild_degraded_global_artifacts(
    insight_platform,
) -> None:
    platform = insight_platform
    InsightAnalysisCommandService(platform["engine"]).create_analysis_job(
        command={
            "bookId": str(platform["book"]["id"]),
            "scope": "page",
            "pageIds": [platform["page_ids"][0]],
        },
        idempotency_key="qa-global-partial-analysis",
    )
    assert _run_job(platform, FakeInsightAlgorithms()) == "completed"
    InsightDerivedCommandService(platform["engine"]).create_job(
        book_id=str(platform["book"]["id"]), kind="overview", template="no_spoiler",
        idempotency_key="qa-global-partial-overview",
    )
    assert _run_derived_job(platform, algorithms=FakeDerivedAlgorithms()) == "completed"
    artifact = InsightDerivedRepository(platform["engine"]).get_artifact(
        book_id=str(platform["book"]["id"]), kind="overview", template="no_spoiler",
    )
    assert artifact["status"] == "degraded"


def test_qa_answer_stream_reuses_wall_clock_async_transport(monkeypatch) -> None:
    seen_requests: list[Any] = []

    class FakeAsyncTransport:
        async def complete(self, request, **_kwargs) -> str:
            seen_requests.append(request)
            callback = request.runtime_options.on_stream_chunk
            assert callback is not None
            callback("第一段", "第一段")
            callback("第二段", "第一段第二段")
            return "第一段第二段"

    monkeypatch.setattr(
        "src.shared.ai_transport.AsyncOpenAICompatibleTransport",
        FakeAsyncTransport,
    )
    chunks = list(
        DefaultQAApiAlgorithms().stream_answer(
            question="发生了什么？",
            candidates=[{"document": "漫画资料", "pageNumber": 1}],
            config={
                "chat": {
                    "provider": "custom",
                    "model_name": "test-model",
                    "api_key": "test-key",
                    "custom_base_url": "https://example.com/v1",
                    "openai_options": {
                        "request": {
                            "force_json_output": False,
                            "temperature": None,
                            "extra_body": {},
                        },
                        "execution": {
                            "use_stream": False,
                            "rpm_limit": 0,
                            "transport_retries": 1,
                            "business_retries": 0,
                        },
                    },
                },
                "prompts": {
                    "qa_response": {"content": "只依据资料回答。"},
                    "analysis_system": {"content": "你是漫画分析助手。"},
                },
            },
            cancelled=threading.Event(),
        )
    )

    assert chunks == ["第一段", "第二段"]
    assert len(seen_requests) == 1
    request = seen_requests[0]
    assert request.runtime_options.timeout is None
    assert request.openai_options.request.temperature is None
    assert request.messages[0] == {
        "role": "system",
        "content": "你是漫画分析助手。",
    }
    prompt = request.messages[1]["content"]
    assert all(prompt.count(text) == 1 for text in ("漫画资料", "只依据资料回答。", "发生了什么？"))


def test_qa_reranker_honors_current_retry_and_timeout_config(
    monkeypatch,
) -> None:
    requests: list[Any] = []
    retry_counts: list[int] = []

    class FakeAsyncTransport:
        def __init__(self, *, max_retries: int) -> None:
            retry_counts.append(max_retries)

        async def rerank(self, request):
            requests.append(request)
            if len(requests) == 1:
                return {"results": []}
            return {
                "results": [
                    {"index": 0, "relevance_score": 0.8},
                ]
            }

    async def immediate_sleep(_seconds: float) -> None:
        return None

    monkeypatch.setattr(
        "src.shared.ai_transport.AsyncOpenAICompatibleTransport",
        FakeAsyncTransport,
    )
    monkeypatch.setattr("src.backend_v2.insight.qa.asyncio.sleep", immediate_sleep)

    result = DefaultQAApiAlgorithms().rerank(
        question="发生了什么？",
        candidates=[{"document": "漫画资料", "pageNumber": 1}],
        top_k=1,
        config={
            "reranker": {
                "provider": "qwen",
                "model_name": "qwen-rerank",
                "custom_base_url": "",
                "api_key": "test-key",
                "transport_retries": 1,
                "business_retries": 1,
                "timeout_seconds": 0,
            }
        },
    )

    assert retry_counts == [1]
    assert len(requests) == 2
    assert requests[0].timeout is None
    assert result == [
        {
            "document": "漫画资料",
            "pageNumber": 1,
            "rerankScore": 0.8,
        }
    ]


def test_qa_reranker_rejects_partial_results(monkeypatch) -> None:
    class FakeAsyncTransport:
        def __init__(self, *, max_retries: int) -> None:
            assert max_retries == 1

        async def rerank(self, _request):
            return {
                "results": [
                    {"index": 0, "relevance_score": 0.8},
                ]
            }

    monkeypatch.setattr(
        "src.shared.ai_transport.AsyncOpenAICompatibleTransport",
        FakeAsyncTransport,
    )

    with pytest.raises(QAConflict, match="count does not match"):
        DefaultQAApiAlgorithms().rerank(
            question="发生了什么？",
            candidates=[
                {"document": "第一份资料"},
                {"document": "第二份资料"},
            ],
            top_k=2,
            config={
                "reranker": {
                    "provider": "qwen",
                    "model_name": "qwen-rerank",
                    "custom_base_url": "",
                    "api_key": "test-key",
                    "transport_retries": 1,
                    "business_retries": 0,
                    "timeout_seconds": 0,
                }
            },
        )


def test_qa_http_response_streams_without_creating_job_history(
    insight_platform,
) -> None:
    platform = insight_platform
    InsightAnalysisCommandService(platform["engine"]).create_analysis_job(
        command={
            "bookId": str(platform["book"]["id"]),
            "scope": "full",
        },
        idempotency_key="qa-stream-analysis",
    )
    assert _run_job(platform, FakeInsightAlgorithms()) == "completed"
    with platform["engine"].connect() as connection:
        jobs_before = len(list(connection.execute(select(jobs.c.id)).scalars()))
    qa_algorithms = FakeQAApiAlgorithms()
    app = Flask("qa-test")
    app.register_blueprint(
        create_insight_blueprint(
            engine=platform["engine"],
            data_root=platform["data_root"],
            qa_algorithms=qa_algorithms,
            profile=LOCAL_PROFILE,
        )
    )
    client = app.test_client()
    response = client.post(
        f"/api/v2/insight/books/{platform['book']['id']}/qa",
        json={"question": "发生了什么？", "mode": "exact"},
        buffered=False,
    )
    worker = InsightQAWorkerService(
        data_root=platform["data_root"],
        engine=platform["engine"],
        worker_epoch_id=platform["epoch_id"],
        algorithms=FakeQARetrievalAlgorithms(),
    )
    worker._query_chroma = lambda **_kwargs: [
        {
            "id": "page-result",
            "type": "page",
            "pageId": platform["page_ids"][0],
            "pageNumber": 1,
            "document": "关键事件",
            "vectorScore": 0.9,
            "hybridScore": 0.9,
        }
    ]
    assert worker.run_one()
    payload = b"".join(response.response).decode("utf-8")
    assert response.status_code == 200
    assert "event: chunk" in payload
    assert "答案" in payload
    assert "event: done\ndata: {}\n\n" in payload
    assert "suggestedQuestions" not in payload
    assert qa_algorithms.rerank_calls == 0
    with platform["engine"].connect() as connection:
        assert len(
            list(connection.execute(select(jobs.c.id)).scalars())
        ) == jobs_before
        assert connection.execute(
            select(transient_requests.c.id)
        ).scalar_one_or_none() is None

    qa_algorithms.stream_answer = lambda **_kwargs: iter(())
    empty_response = client.post(
        f"/api/v2/insight/books/{platform['book']['id']}/qa",
        json={"question": "不要把空回答标成成功", "mode": "exact"},
        buffered=False,
    )
    assert worker.run_one()
    empty_payload = b"".join(empty_response.response).decode("utf-8")
    assert "event: error" in empty_payload
    assert "QA provider returned an empty answer" in empty_payload
    assert "event: done" not in empty_payload
@pytest.fixture()
def storyboard_platform(insight_platform):
    from tests_backend.v2.online_model_fixture import add_model_card

    settings = SettingsRepository(insight_platform["engine"])
    edit_id = add_model_card(settings, "openai", "storyboard-image-model", "imageToImage", api_key="fixture-edit")
    insight, = settings.load(domains=("insight",))["settings"]
    insight["payload"]["imageEdit"] = {"provider": edit_id}
    settings.save_transaction(settings=(SettingMutation("insight", insight["payload"], insight["revision"]),))
    return insight_platform


def test_authored_storyboards_fill_missing_pages_without_replacing_or_regenerating(storyboard_platform, monkeypatch):
    platform = storyboard_platform
    engine = platform["engine"]
    book_id = str(platform["book"]["id"])
    InsightAnalysisCommandService(engine).create_analysis_job(
        command={"bookId": book_id, "scope": "full"}, idempotency_key="authored-analysis",
    )
    assert _run_job(platform, FakeInsightAlgorithms()) == "completed"
    repository = ContinuationRepository(engine)
    project = repository.sync_latest(book_id=book_id, idempotency_key="authored-sync")
    project_id = project["projectId"]
    project = repository.update_project(
        project_id=project_id, base_revision=project["revision"], idempotency_key="authored-config",
        config={**project["config"], "pageCount": 2, "editableDialogue": True},
    )
    script = repository.update_script(
        project_id=project_id, base_revision=0, content="第 1 页\n举牌\n第 2 页\n空镜", idempotency_key="authored-script",
    )
    app = Flask("storyboard-test")
    app.register_blueprint(create_insight_blueprint(engine=engine, data_root=platform["data_root"], profile=LOCAL_PROFILE))
    client = app.test_client()
    character = repository.create_character(
        project_id=project_id, name="主持人", aliases=[], enabled=True, payload={}, idempotency_key="authored-cast",
    )
    form = repository.create_form(
        character_id=character["characterId"], name="正装", payload={}, idempotency_key="authored-form",
    )
    ref_id = repository.story_source(project_id=project_id)["pages"][0]["assetId"]
    ref = AssetStorageService(platform["data_root"], engine).get_record(ref_id)
    repository.bind_form_reference(
        form_id=form["formId"], base_revision=form["revision"], asset_id=ref_id,
        thumbnail_asset_id=ref_id, content_checksum=ref.checksum, idempotency_key="authored-reference",
    )
    first = {"ordinal": 1, "storyText": "举牌", "continuityText": "", "characters": ["主持人"],
             "characterFormIds": {character["characterId"]: form["formId"]}, "panels": [
        {"action": "手举牌子", "frame": [30, 40, 950, 960], "figures": [], "dialogue": [
            {"speaker": "", "text": "开场", "direction": "vertical", "box": [800, 100, 900, 400]},
        ]},
    ]}
    second = {"ordinal": 2, "storyText": "空镜", "continuityText": "", "characters": [],
              "panels": [{"action": "门外", "dialogue": []}]}

    def save(key, pages, **changes):
        return client.post(
            f"/api/v2/insight/continuation/projects/{project_id}/storyboards",
            headers={"Idempotency-Key": f"save-storyboards-{key}"},
            json={"baseRevision": project["revision"], "scriptRevision": script["revision"], "pages": pages, **changes},
        )

    assert save("project", [first], baseRevision=1).status_code == 409
    assert save("script", [first], scriptRevision=2).status_code == 409
    assert save("duplicate", [first, first]).status_code == 422
    assert save("range", [{**first, "ordinal": 3}]).status_code == 422
    assert save("invalid", [first, {**second, "panels": []}]).status_code == 422
    assert save("unknown", [{**first, "drawingNotes": "不会传到逐格画面"}]).status_code == 422
    no_box = {"action": "推门", "dialogue": [{"speaker": "", "text": "咔", "direction": "horizontal"}]}
    assert save("dialogue", [{**first, "panels": [no_box]}]).status_code == 422
    assert repository.bootstrap(book_id=book_id)["project"]["pages"] == []
    assert save("first", [first]).status_code == 201
    assert save("first", [first]).get_json() == {"ordinals": [1]}
    assert save("overwrite", [second, {**first, "storyText": "误改"}]).status_code == 409
    assert save("second", [second]).status_code == 201
    before = repository.bootstrap(book_id=book_id)["project"]["pages"]
    assert before[0]["payload"]["dialogueText"] == "开场"
    assert before[0]["payload"]["characterFormIds"] == first["characterFormIds"]
    assert before[0]["castReferences"][0]["activeFormId"] == form["formId"]
    assert before[0]["payload"]["lettering"][0]["box"] == [800, 100, 900, 400]
    assert before[1]["payload"]["lettering"] == []
    assert [p["payload"]["storyText"] for p in before] == ["举牌", "空镜"]

    algorithms = FakeContinuationAlgorithms()
    monkeypatch.setattr(algorithms, "generate_page", lambda **kw: pytest.fail("existing storyboard regenerated"))
    monkeypatch.setattr("src.backend_v2.insight.continuation.review_page", lambda *args, **kwargs: [])
    jobs = JobQueueRepository(engine)
    worker = ContinuationWorkerService(data_root=platform["data_root"], engine=engine, jobs=jobs, algorithms=algorithms)
    ContinuationCommandService(engine).create_chapter_job(book_id=book_id, idempotency_key="authored-render")
    fence = jobs.claim_next(worker_epoch_id=platform["epoch_id"])
    while (step := jobs.next_step(fence)) is not None:
        worker.handle(fence, step)
    assert jobs.finish_if_complete(fence) == "completed"
    assert not algorithms.script_contexts
    assert len(algorithms.image_prompts) == 2
    after = repository.bootstrap(book_id=book_id)["project"]["pages"]
    assert [p["payload"] for p in after] == [p["payload"] for p in before]


def _reading_body(platform):
    pages = InsightRepository(platform["engine"]).list_pages(
        book_id=platform["book"]["id"], chapter_id=None, after=0, limit=100,
    )["items"]
    return {
        "pages": [{"pageNumber": p["displayPageNumber"], "pageId": p["pageId"], "assetId": p["sourceAssetId"]}
                  for p in pages],
        "sections": [{"endPage": 1, "text": "旅人进站。"}, {"endPage": 2, "text": "车已经开走。"}],
    }


def test_continuation_reading_is_scoped_versioned_and_bound_to_originals(insight_platform, monkeypatch):
    platform = insight_platform
    engine, book = platform["engine"], platform["book"]["id"]
    app = Flask("continuation-reading")
    app.register_blueprint(create_insight_blueprint(engine=engine, data_root=platform["data_root"], profile=LOCAL_PROFILE))
    client = app.test_client()
    url = f"/api/v2/insight/books/{book}/continuation"
    body = _reading_body(platform)

    def save(key, **changes):
        return client.put(url + "/reading", headers={"Idempotency-Key": key}, json={**body, **changes})

    monkeypatch.setattr(SettingsResolver, "resolve_insight", lambda *a, **k: pytest.fail("unexpected model lookup"))
    for sections in ([], [{"endPage": 2, "text": " "}], body["sections"][:1], body["sections"] * 2):
        assert save("invalid", sections=sections).status_code == 422
    assert save("mismatch", pages=body["pages"][::-1]).status_code == 409
    assert client.get(url).get_json()["project"] is None
    initial = {"旅人": "第 1 页，灰色大衣。"}
    assert save("invalid-character", characters={"旅人": " "}).status_code == 422
    result = save("create", characters=initial)
    assert result.status_code == 200, result.get_json()
    project = result.get_json()
    assert project["sourceKind"] == "reading" and project["sourceRunId"] is None
    assert save("create", characters=initial).get_json() == project
    assert project["characters"][0]["payload"]["description"] == initial["旅人"]
    assert save("overwrite").status_code == 409
    assert client.get(url).get_json()["ready"]
    repo = ContinuationRepository(engine)
    pid = project["projectId"]
    context = repo.story_source(project_id=pid)
    assert context["pages"] == body["pages"] and context["reading"] == body["sections"]
    repo.update_project(project_id=pid, base_revision=1, idempotency_key="cut",
                        config={**project["config"], "sourcePage": 1, "pageCount": 3})
    cut = repo.story_source(project_id=pid)
    assert cut["pages"] == body["pages"][:1] and cut["reading"] == body["sections"][:1]
    assert "进站" in cut["content"] and "开走" not in cut["content"]
    assert save("stale", projectId=pid, baseRevision=1).status_code == 409
    updated = save("edit", projectId=pid, baseRevision=2, pages=cut["pages"], characters={"旅人": "旧描述"},
                   sections=[{"endPage": 1, "text": "旅人提着大衣跑进站。"}])
    assert updated.get_json()["revision"] == 3 and updated.get_json()["config"]["pageCount"] == 3
    assert updated.get_json()["characters"] == project["characters"]
    repo.update_project(project_id=pid, base_revision=3, idempotency_key="restore-end",
                        config=project["config"])
    reopened = repo.story_source(project_id=pid)
    assert "大衣" in reopened["content"] and "开走" in reopened["content"]
    with engine.connect() as connection:
        assert not connection.execute(select(analysis_heads).where(analysis_heads.c.book_id == book)).first()
    content = ContentRepository(engine)
    chapter = content.list_chapters(book)["chapters"][0]
    content.reorder_pages(chapter_id=chapter["id"], ordered_ids=platform["page_ids"][::-1],
                          base_revision=chapter["pageOrderRevision"])
    stale = client.get(url).get_json()
    assert not stale["ready"] and stale["missing"] == ["originals"]
    assert stale["project"]["outdatedReading"] == reopened["reading"]
    with pytest.raises(InsightConflict):
        repo.story_source(project_id=pid)
    assert save("wrong-edition", projectId=pid, baseRevision=4).status_code == 409
    revised = save("checked-edition", projectId=pid, baseRevision=4,
                   pages=_reading_body(platform)["pages"], sections=[{"endPage": 2, "text": "倒叙，先见车离开再见旅人。"}])
    assert revised.get_json()["revision"] == 5
    current = client.get(url).get_json()
    assert current["ready"] and "outdatedReading" not in current["project"]
    assert "倒叙" in repo.story_source(project_id=pid)["content"]


def test_reading_rechecks_a_shortened_book_without_truncating_a_partial_read(insight_platform):
    platform = insight_platform
    engine, book = platform["engine"], platform["book"]["id"]
    repo, _, upload = _artwork_import_case(platform, reading=True)
    assert upload("drawing").status_code == 200
    draft = repo.bootstrap(book_id=book)["project"]
    pid = draft["projectId"]
    content = ContentRepository(engine)
    original = _reading_body(platform)
    checked = dict(original, projectId=pid, baseRevision=draft["revision"])
    prefix = dict(checked, pages=original["pages"][:1], sections=original["sections"][:1])
    with pytest.raises(InsightConflict):
        repo.save_reading(book_id=book, body=prefix, idempotency_key="short-read")
    content.delete_page(platform["page_ids"][1])
    assert repo.bootstrap(book_id=book)["missing"] == ["originals"]
    with pytest.raises(InsightConflict):
        repo.save_reading(book_id=book, body=checked, idempotency_key="old-index")
    new = repo.save_reading(book_id=book, body=prefix, idempotency_key="checked-all")
    assert new["config"]["sourcePage"] == 1
    assert new["script"] == draft["script"] and new["pages"] == draft["pages"]
    assert repo.story_source(project_id=pid)["reading"] == original["sections"][:1]
    _import_insight_test_page(platform, chapter_id=platform["chapter"]["id"],
                              logical_path="page-3.png", color=(255, 0, 0), idempotency_key="extra")
    assert repo.bootstrap(book_id=book)["ready"]
    restored = repo.save_reading(book_id=book, idempotency_key="expanded",
                                 body=dict(_reading_body(platform), projectId=pid, baseRevision=new["revision"]))
    assert restored["config"]["sourcePage"] == 2
    assert restored["pages"] == draft["pages"]
    cut = repo.update_project(project_id=pid, base_revision=restored["revision"], idempotency_key="earlier",
                              config={**restored["config"], "sourcePage": 1})
    replacement = BytesIO()
    Image.new("RGB", (64, 64), "blue").save(replacement, "PNG")
    root = platform["data_root"]
    ImageImportService(data_root=root, repository=content, storage=AssetStorageService(root, engine)).replace_page_source(
        page_id=platform["page_ids"][0], base_source_revision=1,
        upload=BytesIO(replacement.getvalue()), idempotency_key="replacement",
    )
    assert repo.bootstrap(book_id=book)["missing"] == ["originals"]
    truncated = dict(prefix, baseRevision=cut["revision"], pages=_reading_body(platform)["pages"][:1])
    with pytest.raises(InsightConflict):
        repo.save_reading(book_id=book, body=truncated, idempotency_key="unverified-tail")
    edited = dict(_reading_body(platform), projectId=pid, baseRevision=cut["revision"])
    updated = repo.save_reading(book_id=book, body=edited, idempotency_key="verified-tail")
    assert updated["config"]["sourcePage"] == 1 and updated["pages"] == draft["pages"]


def test_continuation_reading_keeps_user_named_characters_and_explicit_aliases(insight_platform):
    engine, book = insight_platform["engine"], insight_platform["book"]["id"]
    repo = ContinuationRepository(engine)
    body = _reading_body(insight_platform)
    project = repo.save_reading(book_id=book, body=dict(body, characters={"Rin": "初读"}), idempotency_key="read")
    pid, role = project["projectId"], project["characters"][0]
    repo.update_character(character_id=role["characterId"], base_revision=role["revision"],
                          name="凛", aliases=["Rin", "玲"], enabled=True, payload={"description": "校订"},
                          idempotency_key="rename")
    repo.create_form(character_id=role["characterId"], name="校服", payload={}, idempotency_key="form")
    current = repo.bootstrap(book_id=book)["project"]
    changes = dict(body, projectId=pid, baseRevision=current["revision"],
                   characters={"RIN": "旧译名", "玲": "初读错名", "凛": "旧描述", "青木凛": "另一位"})
    saved = repo.save_reading(book_id=book, body=changes, idempotency_key="reread")
    assert {c["name"] for c in saved["characters"]} == {"凛", "青木凛"}
    assert current["characters"][0] in saved["characters"]
    with engine.connect() as conn:
        assert conn.scalar(select(continuation_character_forms.c.character_id)) == role["characterId"]


def test_analysis_sync_only_targets_the_draft_that_was_opened(insight_platform):
    engine, book = insight_platform["engine"], insight_platform["book"]["id"]
    repo = ContinuationRepository(engine)
    draft = repo.save_reading(book_id=book, body=_reading_body(insight_platform), idempotency_key="read")
    InsightAnalysisCommandService(engine).create_analysis_job(
        command={"bookId": book, "scope": "full"}, idempotency_key="analysis",
    )
    assert _run_job(insight_platform, FakeInsightAlgorithms()) == "completed"
    app = Flask("sync")
    app.register_blueprint(create_insight_blueprint(engine=engine, data_root=insight_platform["data_root"],
                                                   profile=LOCAL_PROFILE))
    client = app.test_client()
    url = f"/api/v2/insight/books/{book}/continuation/sync-analysis"

    def sync(key, **body):
        return client.post(url, json=body, headers={"Idempotency-Key": key})

    pid = draft["projectId"]
    edited = repo.update_project(project_id=pid, base_revision=draft["revision"], idempotency_key="edit",
                                 config={**draft["config"], "direction": "保留新稿"}, series_notes="后续待定")
    assert sync("stale-auto-create").status_code == 409
    assert sync("other", projectId="other", baseRevision=edited["revision"]).status_code == 409
    assert sync("earlier", projectId=pid, baseRevision=draft["revision"]).status_code == 409
    assert repo.bootstrap(book_id=book)["project"]["sourceKind"] == "reading"
    result = sync("confirmed", projectId=pid, baseRevision=edited["revision"])
    assert result.status_code == 200
    assert result.get_json()["config"]["direction"] == "保留新稿"
    assert result.get_json()["seriesNotes"] == "后续待定"
    assert sync("confirmed", projectId=pid, baseRevision=edited["revision"]).get_json() == result.get_json()
    assert sync("confirmed", projectId=pid, baseRevision=1).status_code == 409


@pytest.mark.parametrize("problem", ["missing", "stale", "partial"])
def test_reading_only_offers_a_usable_analysis_snapshot(insight_platform, problem):
    engine, book = insight_platform["engine"], insight_platform["book"]["id"]
    repo = ContinuationRepository(engine)
    draft = repo.save_reading(book_id=book, body=_reading_body(insight_platform), idempotency_key="read")
    InsightAnalysisCommandService(engine).create_analysis_job(
        command={"bookId": book, "scope": "full"}, idempotency_key="analysis",
    )
    result = _run_job(insight_platform, FakeInsightAlgorithms(fail_page=2 if problem == "partial" else None))
    assert result == ("completed_with_errors" if problem == "partial" else "completed")
    if problem != "partial":
        with engine.begin() as conn:
            conn.execute(update(timeline_versions).where(timeline_versions.c.book_id == book).values(
                **({"is_active": False} if problem == "missing" else {"status": "stale"})))
    state = repo.bootstrap(book_id=book)
    assert state["ready"] and state["activeRunId"]
    assert not state["project"]["canSwitchToAnalysis"]
    with pytest.raises(InsightConflict):
        repo.sync_latest(book_id=book, idempotency_key="unavailable",
                         expected_project_id=draft["projectId"], base_revision=draft["revision"])
    assert repo.bootstrap(book_id=book)["project"]["sourceKind"] == "reading"


def test_continuation_reading_and_official_analysis_do_not_replace_each_other(insight_platform):
    engine, book = insight_platform["engine"], insight_platform["book"]["id"]
    repo = ContinuationRepository(engine)
    body = _reading_body(insight_platform)
    project = repo.save_reading(book_id=book, body=body, idempotency_key="reading")
    pid = project["projectId"]
    repo.update_script(project_id=pid, base_revision=0, content="保留已确认剧本", idempotency_key="script")
    InsightAnalysisCommandService(engine).create_analysis_job(
        command={"bookId": book, "scope": "full"}, idempotency_key="analysis",
    )
    assert _run_job(insight_platform, FakeInsightAlgorithms()) == "completed"
    current = repo.bootstrap(book_id=book)["project"]
    assert current["sourceKind"] == "reading" and current["canSwitchToAnalysis"]
    synced = repo.sync_latest(book_id=book, idempotency_key="explicit",
                              expected_project_id=pid, base_revision=current["revision"])
    assert synced["sourceKind"] == "analysis" and synced["sourceRunId"]
    assert synced["script"]["content"] == "保留已确认剧本"
    assert repo.story_source(project_id=pid)["reading"] == body["sections"]
    with pytest.raises(InsightConflict):
        repo.save_reading(book_id=book, body=dict(body, projectId=pid, baseRevision=synced["revision"]),
                          idempotency_key="protect")


def _artwork_import_case(platform, *, reading=False):
    engine, root = platform["engine"], platform["data_root"]
    book = str(platform["book"]["id"])
    repo = ContinuationRepository(engine)
    if reading:
        project = repo.save_reading(book_id=book, body=_reading_body(platform), idempotency_key="reading")
    else:
        InsightAnalysisCommandService(engine).create_analysis_job(
            command={"bookId": book, "scope": "full"}, idempotency_key="import-analysis",
        )
        assert _run_job(platform, FakeInsightAlgorithms()) == "completed"
        project = repo.sync_latest(book_id=book, idempotency_key="sync")
    pid = project["projectId"]
    script = repo.update_script(project_id=pid, base_revision=0, content="开场", idempotency_key="script")
    line = {"speaker": "", "text": "开场", "direction": "horizontal", "box": [50, 100, 200, 300]}
    repo.create_storyboards(project_id=pid, base_revision=project["revision"], script_revision=script["revision"],
                            idempotency_key="boards", pages=[{
                                "ordinal": 1, "characters": [], "readingOrder": "ltr", "storyText": "门开了",
                                "continuityText": "", "panels": [{"action": "开门", "dialogue": [line]}],
                            }])
    page = repo.bootstrap(book_id=book)["project"]["pages"][0]
    page_id = page["continuationPageId"]
    app = Flask("import-artwork")
    app.register_blueprint(create_insight_blueprint(engine=engine, data_root=root, profile=LOCAL_PROFILE))
    client = app.test_client()
    url = f"/api/v2/insight/continuation/pages/{page_id}/image-versions"

    def upload(key, color="white", size=(100, 150), **body):
        data = BytesIO()
        Image.new("RGB", size, color).save(data, "PNG")
        data.seek(0)
        return client.post(url, headers={"Idempotency-Key": key},
                           data={"file": (data, "page.png"), "baseRevision": page["revision"], **body})

    return repo, page, upload


def test_series_notes_are_an_independent_versioned_project_edit(insight_platform):
    repo, _, _ = _artwork_import_case(insight_platform, reading=True)
    book = str(insight_platform["book"]["id"])
    original = repo.bootstrap(book_id=book)["project"]
    assert original["seriesNotes"] == ""
    pid = original["projectId"]
    app = Flask("series-notes")
    app.register_blueprint(create_insight_blueprint(
        engine=repo.engine, data_root=insight_platform["data_root"], profile=LOCAL_PROFILE,
    ))
    client = app.test_client()

    def save(key, project, **changes):
        return client.patch(
            f"/api/v2/insight/continuation/projects/{pid}",
            headers={"Idempotency-Key": key},
            json={"baseRevision": project["revision"], "config": project["config"], **changes},
        )

    note = "已定：只写到开门。\n设想：下次可能来访。"
    assert save("bad", original, seriesNotes=[]).status_code == 422
    stored = save("note", original, seriesNotes=note).get_json()
    assert stored["seriesNotes"] == note
    assert save("note", original, seriesNotes=note).get_json() == stored
    assert save("note", original, seriesNotes="改写").status_code == 409
    assert save("stale", original, seriesNotes="改写").status_code == 409
    # Existing clients send only the current episode's settings.
    saved = save("old-client", stored).get_json()
    assert repo.bootstrap(book_id=book)["project"]["seriesNotes"] == note
    assert saved["pages"] == original["pages"] and saved["script"] == original["script"]
    assert note not in repo.story_source(project_id=pid)["content"]
    with pytest.raises(InsightConflict, match="采用"):
        repo.start_next_episode(book_id=book, base_revision=saved["revision"], idempotency_key="too-early")
    assert save("clear", saved, seriesNotes="").get_json()["seriesNotes"] == ""


def test_reset_restores_the_last_published_episode_notes(insight_platform):
    repo, _, upload = _artwork_import_case(insight_platform, reading=True)
    book = str(insight_platform["book"]["id"])
    draft = repo.bootstrap(book_id=book)["project"]
    first = repo.update_project(
        project_id=draft["projectId"], base_revision=draft["revision"], idempotency_key="initial-note",
        config={**draft["config"], "pageCount": 1}, series_notes="上话停在门口",
    )
    reading = _reading_body(insight_platform)
    reading["sections"][-1]["text"] = "修正后的原作内容"
    saved = repo.save_reading(book_id=book, idempotency_key="reread", body={
        **reading, "projectId": first["projectId"], "baseRevision": first["revision"],
    })
    assert saved["seriesNotes"] == first["seriesNotes"]
    assert upload("drawing").status_code == 200
    second = repo.start_next_episode(book_id=book, base_revision=saved["revision"], idempotency_key="next")
    edited = repo.update_project(
        project_id=second["projectId"], base_revision=second["revision"], idempotency_key="edit-note",
        config=second["config"], series_notes="本话已开门",
    )
    repo.clear(book_id=book, expected_project_id=second["projectId"], base_revision=edited["revision"],
               idempotency_key="clear-draft")
    reset = repo.bootstrap(book_id=book)["project"]
    assert reset["episode"] == 2 and reset["seriesNotes"] == first["seriesNotes"]
    assert repo.story_source(project_id=reset["projectId"])["reading"] == reading["sections"]


def _draw_service_page(platform, book):
    engine = platform["engine"]
    queue = JobQueueRepository(engine)
    worker = ContinuationWorkerService(data_root=platform["data_root"], engine=engine, jobs=queue,
                                       algorithms=FakeContinuationAlgorithms())
    ContinuationCommandService(engine).create_images_job(book_id=book, ordinals=[1], idempotency_key="redraw")
    fence = queue.claim_next(worker_epoch_id=platform["epoch_id"])
    while (step := queue.next_step(fence)) is not None:
        worker.handle(fence, step)
    assert queue.finish_if_complete(fence) == "completed"


@pytest.fixture()
def form_import_case(insight_platform, monkeypatch):
    platform = insight_platform
    book = str(platform["book"]["id"])
    repo, _, upload_page = _artwork_import_case(platform, reading=True)
    monkeypatch.setattr(SettingsResolver, "resolve_insight", lambda *a, **k: pytest.fail("unexpected model lookup"))
    project = repo.bootstrap(book_id=book)["project"]
    person = repo.create_character(project_id=project["projectId"], name="访客", aliases=[], enabled=True,
                                   payload={}, idempotency_key="guest")
    form = repo.create_form(character_id=person["characterId"], name="便装", payload={}, idempotency_key="casual")
    app = Flask("form-import")
    app.register_blueprint(create_insight_blueprint(
        engine=platform["engine"], data_root=platform["data_root"], profile=LOCAL_PROFILE,
    ))
    client = app.test_client()
    url = f"/api/v2/insight/continuation/forms/{form['formId']}"

    def send(key, revision, color, path="image-versions"):
        file = BytesIO()
        Image.new("RGB", (48, 32), color).save(file, "PNG")
        file.seek(0)
        return client.post(f"{url}/{path}", headers={"Idempotency-Key": key},
                           data={"baseRevision": revision, "file": (file, "sheet.png")})

    def adopt(version, revision):
        return client.post(f"{url}/image-versions/{version}/adopt", headers={"Idempotency-Key": f"adopt-{revision}"},
                           json={"baseRevision": revision}).get_json()

    return repo, project, upload_page, send, adopt


@pytest.mark.parametrize("legacy", [False, True])
def test_import_form_sheet_keeps_source_and_adoption_without_models(form_import_case, legacy):
    repo, project, upload_page, send, adopt = form_import_case
    book = project["bookId"]
    source = send("source", 1, "red", "reference").get_json()
    first = send("first", 2, "green")
    assert first.status_code == 200, first.get_json()
    saved = first.get_json()
    assert saved["revision"] == 3 and saved["referenceAssetId"] == source["referenceAssetId"]
    assert saved["adoptedAssetId"] is None and not saved["imageVersions"][0]["adopted"]
    assert send("first", 2, "green").get_json() == saved
    assert send("first", 2, "blue").status_code == 409
    assert send("stale", 2, "blue").status_code == 409
    adopted = adopt(1, 3)
    newer = send("second", 4, "blue").get_json()
    assert newer["referenceAssetId"] == source["referenceAssetId"]
    assert newer["adoptedAssetId"] == adopted["assetId"] == saved["imageVersions"][0]["assetId"]
    assert [(v["version"], v["adopted"]) for v in newer["imageVersions"]] == [(2, False), (1, True)]
    expected = saved["imageVersions"][0] | {"adopted": True}
    if legacy:
        # Before versioned inheritance, only the adopted asset was copied into a new episode.
        versions = continuation_form_image_versions
        with repo.engine.begin() as connection:
            connection.execute(delete(versions).where(versions.c.form_id == saved["formId"], versions.c.is_adopted))
        newer["imageVersions"].pop()
        expected["thumbnailUrl"] = expected["assetUrl"]
    assert upload_page("page").status_code == 200
    current = repo.bootstrap(book_id=book)["project"]
    repo.update_project(project_id=current["projectId"], base_revision=current["revision"],
                        config={**current["config"], "pageCount": 1}, idempotency_key="one")
    current = repo.bootstrap(book_id=book)["project"]
    following = repo.start_next_episode(book_id=book, base_revision=current["revision"], idempotency_key="following")
    inherited, = repo.list_forms(project_id=following["projectId"])["items"]
    assert inherited["adoptedAssetId"] == adopted["assetId"]
    assert inherited["imageVersions"] == [expected]
    assert repo.list_forms(project_id=project["projectId"])["items"] == [newer]


def test_switch_sheet_preserves_legacy_choice(form_import_case):
    repo, project, _, send, adopt = form_import_case
    old = send("old", 1, "green").get_json()
    original = adopt(1, 2)["assetId"]
    with repo.engine.begin() as connection:
        versions = continuation_form_image_versions
        connection.execute(delete(versions).where(versions.c.form_id == old["formId"]))
    candidate = send("new", 3, "blue").get_json()["imageVersions"][0]
    assert adopt(candidate["version"], 4)["assetId"] == candidate["assetId"]
    form, = repo.list_forms(project_id=project["projectId"])["items"]
    saved, = [v for v in form["imageVersions"] if not v["adopted"]]
    assert adopt(saved["version"], form["revision"])["assetId"] == original


def test_form_import_replays_concurrent_retry(form_import_case, monkeypatch):
    from src.backend_v2.insight import continuation

    repo, project, _, send, _ = form_import_case
    probe = continuation._idempotency_replay
    replies = []

    def finish_first_request(connection, **kwargs):
        result = probe(connection, **kwargs)
        monkeypatch.setattr(continuation, "_idempotency_replay", probe)
        replies.append(send("same", 1, "green").get_json())
        return result

    monkeypatch.setattr(continuation, "_idempotency_replay", finish_first_request)
    retry = send("same", 1, "green")
    assert retry.status_code == 200
    assert [retry.get_json()] == replies == repo.list_forms(project_id=project["projectId"])["items"]


def test_form_list_uses_one_snapshot_during_adoption(form_import_case):
    repo, project, _, send, adopt = form_import_case
    previous = send("first", 1, "green").get_json()

    def adopt_before_loading_versions(_conn, statement, *_args):
        if getattr(statement, "is_select", False) and continuation_form_image_versions in statement.get_final_froms():
            adopt(1, 2)

    event.listen(repo.engine, "before_execute", adopt_before_loading_versions)
    try:
        assert repo.list_forms(project_id=project["projectId"])["items"] == [previous]
    finally:
        event.remove(repo.engine, "before_execute", adopt_before_loading_versions)
    current, = repo.list_forms(project_id=project["projectId"])["items"]
    assert current["adoptedAssetId"] == previous["imageVersions"][0]["assetId"]


def test_continuation_import_page_and_local_edit_without_models(insight_platform, monkeypatch):
    engine, root = insight_platform["engine"], insight_platform["data_root"]
    book = str(insight_platform["book"]["id"])
    repo, page, upload = _artwork_import_case(insight_platform)
    page_id = page["continuationPageId"]
    monkeypatch.setattr(SettingsResolver, "resolve_insight", lambda *a, **k: pytest.fail("unexpected model lookup"))
    first = upload("first")
    assert first.status_code == 200, first.get_json()
    assert first.get_json()["version"] == 1
    assert upload("first").get_json() == first.get_json()
    assert upload("first", "blue").status_code == 409
    assert upload("wrong-shape", size=(150, 100)).status_code == 422
    assert upload("partial", version=1).status_code == 422
    assert upload("bad-box", version=1, box="[0,0,1001,4]").status_code == 422
    box = "[200,200,800,800]"
    assert upload("obsolete", version=2, box=box).status_code == 409
    patch = upload("patch", "blue", (200, 300), version=1, box=box).get_json()
    assert patch["version"] == 2
    storage = AssetStorageService(root, engine)
    with Image.open(storage.resolve_relative_path(storage.get_record(patch["assetId"]).relative_path)) as merged:
        assert merged.size == (100, 150)
        assert merged.getpixel((50, 75))[:3] == (0, 0, 255)
        left, top, right, bottom = ImageChops.difference(merged.convert("RGB"), Image.new("RGB", merged.size, "white")).getbbox()
        assert left >= 20 and top >= 30 and right <= 80 and bottom <= 120
    versions = repo.bootstrap(book_id=book)["project"]["pages"][0]["imageVersions"]
    assert [(v["version"], v["active"], v["editableDialogue"]) for v in versions] == [(2, False, True), (1, True, True)]
    with engine.connect() as connection:
        for layout, generation in connection.execute(select(
            continuation_image_versions.c.dialogue_layout_json, continuation_image_versions.c.generation_json,
        ).where(continuation_image_versions.c.continuation_page_id == page_id)):
            assert json.loads(layout)[0]["text"] == "开场"
            assert json.loads(generation) == {"readingOrder": "ltr", "dialogueText": "开场"}
    repo.switch_image_version(continuation_page_id=page_id, version=2, base_revision=page["revision"],
                              idempotency_key="adopt")
    assert upload("old", "red").status_code == 409
    assert upload("first").get_json() == first.get_json()
    assert repo.bootstrap(book_id=book)["project"]["pages"][0]["imageVersions"][0]["active"]
    resized = upload("resized", "black", (200, 300), baseRevision=page["revision"] + 1).get_json()
    record = storage.get_record(resized["assetId"])
    assert (record.width, record.height) == (100, 150)


def test_continuation_switch_during_import_does_not_attach_a_stale_patch(insight_platform, monkeypatch):
    repo, page, upload = _artwork_import_case(insight_platform)
    assert upload("first").status_code == upload("candidate", "black").status_code == 200
    publish = ImageImportService.publish_standalone_image

    def switch_while_saving(self, stream):
        assets = publish(self, stream)
        repo.switch_image_version(continuation_page_id=page["continuationPageId"], version=2,
                                  base_revision=page["revision"], idempotency_key="other-window")
        return assets

    monkeypatch.setattr(ImageImportService, "publish_standalone_image", switch_while_saving)
    assert upload("stale", "blue", version=1, box="[0,0,500,500]").status_code == 409
    book = str(insight_platform["book"]["id"])
    versions = repo.bootstrap(book_id=book)["project"]["pages"][0]["imageVersions"]
    assert [(v["version"], v["active"]) for v in versions] == [(2, True), (1, False)]


def test_continuation_service_keeps_a_different_composition_as_a_candidate(storyboard_platform):
    book = str(storyboard_platform["book"]["id"])
    repo, _, upload = _artwork_import_case(storyboard_platform)
    assert upload("landscape", size=(120, 80)).status_code == 200
    _draw_service_page(storyboard_platform, book)
    candidate, original = repo.bootstrap(book_id=book)["project"]["pages"][0]["imageVersions"]
    assert original["active"] and not candidate["active"]
    storage = AssetStorageService(storyboard_platform["data_root"], storyboard_platform["engine"])
    asset = storage.get_record(candidate["assetId"])
    assert (asset.width, asset.height) == (48, 64)


@pytest.mark.parametrize("reading", [False, True])
def test_continuation_swaps_drawing_channels_on_the_same_lettered_page(storyboard_platform, reading):
    from src.backend_v2.insight.continuation_delivery import open_typesetting_chapter

    platform = storyboard_platform
    engine, root = platform["engine"], platform["data_root"]
    book = str(platform["book"]["id"])
    repo, page, upload = _artwork_import_case(platform, reading=reading)
    assert upload("original", size=(96, 128)).status_code == 200
    delivery = open_typesetting_chapter(engine, root, book, page_ordinal=1)
    editor = ContentRepository(engine)
    before = editor.get_page_document(delivery["pageId"])
    saved, _ = editor.mutate_page_document(
        page_id=delivery["pageId"], base_revision=before["documentRevision"],
        mutations=[{
            "op": "patch", "bubbleId": before["bubbles"][0]["bubbleId"], "clientMutationId": "dialogue",
            "fields": {"translatedText": "开门。", "coords": [12, 12, 72, 50], "fontSize": 14},
        }],
        idempotency_key="user-lettering",
    )

    # The service draws the same aspect ratio at half resolution.
    _draw_service_page(platform, book)
    page_id = page["continuationPageId"]
    repo.switch_image_version(continuation_page_id=page_id, version=2, base_revision=1, idempotency_key="pick")
    assert open_typesetting_chapter(engine, root, book)["pagesUpdated"] == 1
    assert upload("touch-up", "green", (192, 256), baseRevision=2, version=2, box="[0,0,500,500]").status_code == 200
    repo.switch_image_version(continuation_page_id=page_id, version=3, base_revision=2, idempotency_key="pick-patch")
    assert open_typesetting_chapter(engine, root, book)["pagesUpdated"] == 1
    after = editor.get_page_document(delivery["pageId"])
    assert after["bubbles"] == [
        {**bubble, "updatedRevision": after["documentRevision"]} for bubble in saved["document"]["bubbles"]
    ]
    latest, previous, _ = repo.bootstrap(book_id=book)["project"]["pages"][0]["imageVersions"]
    assert latest["referenceAssetIds"] == previous["referenceAssetIds"]
    assert latest["guideUrl"] == previous["guideUrl"]


def test_continuation_manual_patch_inherits_drawing_without_spending_an_automatic_retry():
    from src.backend_v2.insight.continuation import _redraw_generation

    drawing = {"readingOrder": "ltr", "dialogueText": "开场", "referenceAssetIds": ["reference"]}
    repair = dict(drawing, repairOf=1, repairFrom=2, autoRepairRevision=3, repairRegion={"box": [5, 5, 10, 10]})
    assert _redraw_generation(repair) == drawing


@pytest.mark.parametrize("reading", [False, True])
def test_continuation_chapter_reuses_steps_and_carries_adopted_ending(storyboard_platform, monkeypatch, reading):
    from src.backend_v2.insight.continuation_delivery import (
        continuation_export_images,
        open_typesetting_chapter,
    )
    from src.shared.continuation_guide import pixel_box

    platform = storyboard_platform
    engine = platform["engine"]
    book_id = str(platform["book"]["id"])
    repository = ContinuationRepository(engine)
    if reading:
        project = repository.save_reading(book_id=book_id, body=_reading_body(platform), idempotency_key="reading")
    else:
        InsightAnalysisCommandService(engine).create_analysis_job(
            command={"bookId": book_id, "scope": "full"}, idempotency_key="episode-analysis",
        )
        assert _run_job(platform, FakeInsightAlgorithms()) == "completed"
        project = repository.sync_latest(book_id=book_id, idempotency_key="episode-sync")
    project = repository.update_project(
        project_id=project["projectId"], base_revision=project["revision"],
        config={"pageCount": 6, "styleReferencePages": 1, "direction": "",
                "sourcePage": 1, "editableDialogue": True},
        idempotency_key="episode-config", series_notes="尚未发生的设想",
    )
    repository.create_character(
        project_id=project["projectId"], name="中野三玖", aliases=["三玖"], enabled=True,
        payload={}, idempotency_key="episode-cast",
    )

    class SceneAlgorithms(FakeContinuationAlgorithms):
        def generate_page(self, **kwargs):
            ordinal = kwargs["ordinal"]
            dialogue = [{"speaker": "三玖", "box": [400, 100, 800, 500], "text": "你好", "direction": "vertical"}]
            if ordinal == 6:
                dialogue.append({"speaker": "", "box": [100, 550, 320, 900], "text": "雨停了", "direction": "vertical"})
            return {
                **super().generate_page(**kwargs),
                "scene": "车站" if ordinal == 1 else "雨中",
                "outfitChanges": {"三玖": "黄色雨衣"} if ordinal == 2 else {},
                "characters": ["三玖"] if ordinal <= 3 else [],
                "panels": [{
                    "action": "三玖挥手" if ordinal <= 3 else "雨落在屋檐上",
                    "dialogue": dialogue,
                }],
            }

        def generate_image(self, *, prompt, reference_paths, config, size=None):
            if not prompt.startswith("局部修整"):
                assert size == "1024x1024"
                return super().generate_image(prompt=prompt, reference_paths=reference_paths, config=config, size=size)
            assert size is None
            with Image.new("RGB", (48, 64), "orange") as image, BytesIO() as output:
                image.save(output, "PNG")
                return output.getvalue()

    requests = []

    def choose(*, images, page_numbers, characters, scene, config):
        assert page_numbers == [1]
        requests.append(scene)
        changed = bool(scene["outfits"])
        return [{"name": "中野三玖", "pageNumber": 1,
                 "box": [30, 30, 520, 520] if changed else [300, 300, 950, 950],
                 "appearance": "黄色雨衣" if changed else "开场服装"}]

    monkeypatch.setattr("src.backend_v2.insight.continuation.find_character_regions", choose)
    monkeypatch.setattr("src.backend_v2.insight.continuation.review_page", lambda *args, **kwargs: [])
    jobs = JobQueueRepository(engine)
    algorithms = SceneAlgorithms()
    worker = ContinuationWorkerService(data_root=platform["data_root"], engine=engine, jobs=jobs, algorithms=algorithms)
    commands = ContinuationCommandService(engine)

    def finish():
        fence = jobs.claim_next(worker_epoch_id=platform["epoch_id"])
        assert fence is not None
        checkpoints = []
        while (step := jobs.next_step(fence)) is not None:
            checkpoints.append(worker.handle(fence, step))
        assert jobs.finish_if_complete(fence) == "completed"
        return checkpoints

    accepted = commands.create_chapter_job(book_id=book_id, idempotency_key="episode-first")
    assert len(finish()) == 80
    assert jobs.get_job(accepted["jobIds"][0])["target"] == {"continuationAction": "chapter", "stepCount": 80}
    assert algorithms.script_contexts[0]["sourcePage"] == 1
    assert algorithms.script_contexts[0]["direction"] == ""
    assert ("旅人进站" if reading else "第 1 页摘要") in algorithms.script_contexts[0]["bookContext"]
    assert ("车已经开走" if reading else "第 2 页摘要") not in algorithms.script_contexts[0]["bookContext"]
    source = repository.story_source(project_id=project["projectId"])
    assert source["content"] == algorithms.script_contexts[0]["bookContext"]
    assert [page["pageNumber"] for page in source["pages"]] == [1]
    assert project["styleAssetIds"] == [source["pages"][0]["assetId"]]
    assert len(requests) == 2 and requests[1]["outfits"] == {"中野三玖": "黄色雨衣"}
    current = repository.bootstrap(book_id=book_id)["project"]
    first, second, third, *_, last = current["pages"]
    assert first["castReferences"][0]["activeFormId"] != second["castReferences"][0]["activeFormId"]
    assert second["castReferences"][0]["activeFormId"] == third["castReferences"][0]["activeFormId"]
    assert "黄色雨衣" in algorithms.image_prompts[2]
    assert "分镜名：三玖" in algorithms.image_prompts[2]
    assert "最后一张是同一场景已采用的画面" in algorithms.image_prompts[2]
    storage = AssetStorageService(platform["data_root"], engine)
    scene_anchor = storage.get_record(second["imageVersions"][0]["assetId"])
    assert algorithms.image_reference_paths[2][-1] == storage.resolve_relative_path(scene_anchor.relative_path)
    for page, paths in zip(current["pages"], algorithms.image_reference_paths, strict=True):
        guide_id = page["imageVersions"][0]["guideUrl"].rsplit("/", 1)[1]
        assert paths[0] == storage.resolve_relative_path(storage.get_record(guide_id).relative_path)
        with Image.open(paths[0]) as guide:
            assert guide.size == (1024, 1024)
    assert all("整页不生成对白文字" in prompt for prompt in algorithms.image_prompts)
    outfit = next(form for form in third["castReferences"][0]["forms"]
                  if form["formId"] == third["castReferences"][0]["activeFormId"])
    assert all(not page["castReferences"] for page in current["pages"][3:])
    adopted = last["imageVersions"][0]
    assert adopted["editableDialogue"]
    commands.create_chapter_job(book_id=book_id, idempotency_key="episode-complete-replay")
    assert all(result["reused"] for result in finish())
    assert len(algorithms.image_prompts) == 6

    selected_box = [260, 200, 720, 600]
    redraw_id, = commands.create_images_job(
        book_id=book_id, ordinals=[6], idempotency_key="episode-redraw",
        redraw={"box": selected_box, "instruction": "加雨丝", "version": adopted["version"]},
    )["jobIds"]
    with engine.connect() as connection:
        assert connection.scalars(select(job_credential_snapshots.c.role).where(
            job_credential_snapshots.c.job_id == redraw_id,
        )).all() == ["imageEdit"]
    finish()
    versions = repository.bootstrap(book_id=book_id)["project"]["pages"][-1]["imageVersions"]
    candidate = versions[0]
    assert not candidate["active"] and versions[1]["assetId"] == adopted["assetId"]
    with Image.open(storage.resolve_relative_path(storage.get_record(adopted["assetId"]).relative_path)) as previous, \
            Image.open(storage.resolve_relative_path(storage.get_record(candidate["assetId"]).relative_path)) as redraw:
        diff = ImageChops.difference(previous.convert("RGB"), redraw.convert("RGB"))
        left, top, right, bottom = pixel_box(selected_box, previous.size)
        changed = diff.getbbox()
        assert changed and left <= changed[0] < changed[2] <= right and top <= changed[1] < changed[3] <= bottom
    adoption = dict(idempotency_key="episode-adopt", continuation_page_id=last["continuationPageId"],
                    version=candidate["version"], base_revision=last["revision"])
    adopted_version = repository.switch_image_version(**adoption)
    assert repository.switch_image_version(**adoption) == adopted_version
    with pytest.raises(InsightConflict, match="重新核对画面"):
        repository.switch_image_version(**{**adoption, "idempotency_key": "stale-adopt", "version": adopted["version"]})

    delivery = open_typesetting_chapter(engine, platform["data_root"], book_id, page_ordinal=6)
    content = ContentRepository(engine)
    document = content.get_page_document(delivery["pageId"])
    assert 6 in delivery["pendingDialoguePages"]
    assert repository.bootstrap(book_id=book_id)["project"]["pages"][-1]["letteringPending"]
    assert document["bubbles"][0]["payload"]["originalText"] == "你好"
    assert document["bubbles"][0]["payload"]["translatedText"] == ""
    with engine.connect() as connection:
        assert continuation_export_images(connection, repository.project_by_book(book_id))[-1]["assetId"] != candidate["assetId"]
    export_id, = commands.create_export_job(
        book_id=book_id, output_format="zip", idempotency_key="episode-export-with-pending", data_root=platform["data_root"],
    )["jobIds"]
    assert 6 in jobs.get_job(export_id)["target"]["pendingDialoguePages"]
    with engine.connect() as connection:
        assert connection.scalar(select(job_credential_snapshots.c.role).where(
            job_credential_snapshots.c.job_id == export_id,
        )) is None
    finish()
    # A later caption can be read before the first balloon without changing layer order.
    first, caption = [row["bubbleId"] for row in document["bubbles"]]
    content.mutate_page_document(
        page_id=delivery["pageId"], base_revision=document["documentRevision"],
        mutations=[{"op": "patch", "bubbleId": caption, "clientMutationId": "caption",
                    "fields": {"translatedText": "雨过天晴。"}}],
        reading_order=[caption, first], idempotency_key="episode-ending-order",
    )
    # Removing the last editable line is an intentional silent page.
    silent = content.get_page_document(content.list_pages(chapter_id=delivery["chapterId"])["items"][-3]["id"])
    content.mutate_page_document(
        page_id=silent["pageId"], base_revision=silent["documentRevision"], idempotency_key="episode-clear",
        mutations=[{"op": "delete", "bubbleId": silent["bubbles"][0]["bubbleId"], "clientMutationId": "clear"}],
    )
    draft_before_next = repository.bootstrap(book_id=book_id)["project"]
    next_episode = repository.start_next_episode(
        book_id=book_id, base_revision=current["revision"], idempotency_key="episode-next",
    )
    commands.create_script_job(book_id=book_id, idempotency_key="episode-next-script")
    finish()
    assert next_episode["episode"] == 2 and next_episode["projectId"] != current["projectId"]
    with pytest.raises(InsightConflict, match="话号"):
        repository.sync_latest(book_id=book_id, expected_project_id=current["projectId"],
                               base_revision=next_episode["revision"], idempotency_key="earlier-sync")
    assert content.get_chapter_review(delivery["chapterId"])["continuation"] == {
        "sourceBookId": book_id, "projectId": current["projectId"], "episode": 1,
    }
    assert repository.story_source(project_id=next_episode["projectId"])["previousEpisode"] == (
        algorithms.script_contexts[-1]["previousEpisode"]
    )
    earlier = repository.story_source(project_id=project["projectId"])
    assert earlier["content"] == source["content"] and "previousEpisode" not in earlier
    if reading:
        with pytest.raises(InsightConflict):
            repository.save_reading(
                book_id=book_id, body={**_reading_body(platform), "projectId": project["projectId"],
                                       "baseRevision": next_episode["revision"]}, idempotency_key="earlier-reading",
            )
    assert next_episode["config"]["direction"] == ""
    assert next_episode["seriesNotes"] == "尚未发生的设想"
    assert "尚未发生的设想" not in json.dumps(algorithms.script_contexts, ensure_ascii=False)
    with pytest.raises(InsightConflict, match="切换续写草稿"):
        ContinuationCommandService(engine, expected_project_id=current["projectId"]).create_script_job(
            book_id=book_id, idempotency_key="stale-job",
        )
    with pytest.raises(InsightConflict, match="下一话"):
        old_character = draft_before_next["characters"][0]
        repository.delete_character(character_id=old_character["characterId"],
                                    base_revision=old_character["revision"], idempotency_key="stale-delete")
    with pytest.raises(InsightConflict, match="下一话"):
        repository.delete_form(form_id=outfit["formId"], base_revision=1, idempotency_key="stale-form")
    with pytest.raises(InsightConflict, match="下一话"):
        repository.update_project(project_id=current["projectId"], base_revision=current["revision"],
                                  config={**current["config"], "pageCount": 1}, idempotency_key="stale-project")
    with pytest.raises(InsightConflict, match="下一话"):
        repository.update_script(project_id=current["projectId"], base_revision=draft_before_next["script"]["revision"],
                                 content="旧窗口的脚本", idempotency_key="stale-script")
    with pytest.raises(InsightConflict, match="下一话"):
        old_page = draft_before_next["pages"][-1]
        repository.update_page(page_id=old_page["continuationPageId"], base_revision=old_page["revision"],
                               payload=old_page["payload"], idempotency_key="stale-page")
    with pytest.raises(InsightConflict, match="已变化"):
        repository.clear(book_id=book_id, expected_project_id=current["projectId"],
                         base_revision=next_episode["revision"], idempotency_key="stale-clear")
    with pytest.raises(InsightConflict, match="已更新"):
        repository.start_next_episode(book_id=book_id, expected_project_id=current["projectId"],
                                      base_revision=next_episode["revision"], idempotency_key="stale-next")
    assert algorithms.script_contexts[-1]["previousEpisode"]["assetId"] == candidate["assetId"]
    ending = algorithms.script_contexts[-1]["previousEpisode"]["ending"]
    assert ending[-3]["dialogueText"] == ""
    assert ending[-2]["dialogueText"] == "你好"
    assert ending[-1]["dialogueText"] == "雨过天晴。\n你好"
    assert open_typesetting_chapter(engine, platform["data_root"], book_id, episode=1)["chapterId"] == delivery["chapterId"]
    commands.create_pages_job(book_id=book_id, ordinals=[1], idempotency_key="episode-next-page")
    finish()
    returning_character = repository.bootstrap(book_id=book_id)["project"]["pages"][0]["castReferences"][0]
    carried_form = next(form for form in returning_character["forms"]
                        if form["formId"] == returning_character["activeFormId"])
    assert carried_form["assetId"] == outfit["assetId"]
    commands.create_images_job(book_id=book_id, ordinals=[1], idempotency_key="episode-next-image")
    finish()
    assert '"中野三玖":"黄色雨衣"' in algorithms.image_prompts[-1]


def test_continuation_chapter_repairs_only_blockers_and_resumes_before_adoption(storyboard_platform, monkeypatch):
    import httpx
    from PIL import ImageChops, ImageDraw

    platform = storyboard_platform
    engine = platform["engine"]
    book_id = platform["book"]["id"]
    InsightAnalysisCommandService(engine).create_analysis_job(
        command={"bookId": book_id, "scope": "full"}, idempotency_key="auto-quality-analysis",
    )
    assert _run_job(platform, FakeInsightAlgorithms()) == "completed"
    repository = ContinuationRepository(engine)
    project = repository.sync_latest(book_id=book_id, idempotency_key="auto-quality-sync")
    repository.update_project(
        project_id=project["projectId"], base_revision=project["revision"], idempotency_key="auto-quality-config",
        config={"pageCount": 6, "styleReferencePages": 1, "direction": "", "editableDialogue": True},
    )

    repaired, reviewed = [], []

    class Algorithms(FakeContinuationAlgorithms):
        def generate_page(self, *, ordinal, **kwargs):
            return {
                **super().generate_page(ordinal=ordinal, **kwargs),
                "characters": [],
                "panels": [{"action": f"独特的第 {ordinal} 页镜头", "dialogue": [{
                    "speaker": "", "text": "你好", "direction": "vertical", "box": [400, 100, 800, 500],
                }]}],
            }

        def generate_image(self, *, prompt, reference_paths, config, size=None):
            if prompt.startswith(("局部修整第 1 张图", "画出一格新的漫画")):
                whole_panel = prompt.startswith("画出")
                if whole_panel:
                    assert "角色面对镜头，两只手都可见" in prompt and "留 1 个空白气泡" in prompt
                    assert "独特的第 2 页镜头" not in prompt and "上一版的手势仍不对" not in prompt
                    assert "只修第 2 页的手势" not in prompt and "你好" not in prompt
                else:
                    assert "上一版的手势仍不对" in prompt and "只修第 2 页的手势" in prompt
                repaired.append(2)
                with Image.open(reference_paths[0]) as crop, Image.open(reference_paths[1]) as source:
                    assert crop.height < source.height
                    assert (crop.width == source.width) == whole_panel
                    assert source.getpixel((0, 0))[:3] == (255, 165, 0)
                    if whole_panel:
                        assert source.getpixel((source.width // 2, source.height // 2)) == (255, 255, 255)
                    size = crop.size
                with Image.new("RGB", size, "navy" if whole_panel else "teal") as image, BytesIO() as output:
                    image.save(output, format="PNG")
                    return output.getvalue()
            if "最后一张是待修画面" in prompt:
                ordinal = int(prompt.split("回修第 ")[1].split()[0])
                repaired.append(ordinal)
                with Image.open(reference_paths[0]) as guide, Image.open(reference_paths[-1]) as source:
                    assert guide.size != source.size
                    if ordinal == 3 and repaired.count(3) > 1:
                        assert "上一版格线仍不对" in prompt
                        assert source.getpixel((0, 0)) == (255, 165, 0)
                    else:
                        assert source.getpixel((0, 0)) == (120, 80, 160)
                size = (47, 64) if ordinal == 5 else (48, 64)
                with Image.new("RGB", size, "orange") as image, BytesIO() as output:
                    if ordinal == 2:
                        ImageDraw.Draw(image).rectangle((0, 12, 47, 15), fill="white")
                    image.save(output, format="PNG")
                    return output.getvalue()
            return super().generate_image(prompt=prompt, reference_paths=reference_paths, config=config, size=size)

    def review(images, *, image_roles, repair_issues=(), **kwargs):
        ordinal = int(image_roles[0].split("第 ")[1].split()[0])
        reviewed.append((ordinal, bool(repair_issues)))
        assert any("构图草图" in role for role in image_roles)
        if repair_issues:
            assert "重绘前" in image_roles[1]
            with Image.open(BytesIO(images[0])) as candidate, Image.open(BytesIO(images[1])) as source:
                assert candidate.convert("RGB").getpixel((0, 0)) == (255, 165, 0)
                if ordinal == 2 and repaired.count(2) >= 2:
                    assert repair_issues[0]["fix"] == "只修第 2 页的手势"
                    diff = ImageChops.difference(candidate.convert("RGB"), source.convert("RGB")).getbbox()
                    if repaired.count(2) == 2:
                        assert diff == (13, 17, 35, 41)
                    else:
                        assert diff == (1, 14, 47, 63)
                        return []
                else:
                    assert repair_issues[0]["fix"] == f"回修第 {ordinal} 页"
                    if ordinal == 3 and repaired.count(3) > 1:
                        assert source.getpixel((0, 0)) == (255, 165, 0)
                    else:
                        assert source.getpixel((0, 0)) == (120, 80, 160)
        if ordinal == 4:
            raise httpx.ReadTimeout("review provider unavailable")
        if ordinal == 6 and repair_issues:
            page = repository.bootstrap(book_id=book_id)["project"]["pages"][5]
            repository.update_page(
                page_id=page["continuationPageId"], base_revision=page["revision"],
                payload={**page["payload"], "continuityText": "用户在复审期间修改了分镜"},
                idempotency_key="auto-quality-user-edit",
            )
            return []
        if ordinal == 2 and repair_issues:
            return [{"severity": "blocking", "message": "上一版的手势仍不对", "fix": "只修第 2 页的手势",
                     "panel": 1, "observedLocation": "下半页", "repairBox": [250, 250, 750, 650],
                     **({"replacementShot": "角色面对镜头，两只手都可见"} if repaired.count(2) > 1 else {})}]
        return [{"severity": "minor" if ordinal == 1 else "blocking",
                 "message": "上一版格线仍不对" if ordinal == 3 and repair_issues else "分镜核对",
                 "observedLocation": "上半页", "panel": 1, "fix": f"回修第 {ordinal} 页"}]

    monkeypatch.setattr("src.backend_v2.insight.continuation.review_page", review)
    jobs = JobQueueRepository(engine)
    algorithms = Algorithms()
    worker = ContinuationWorkerService(data_root=platform["data_root"], engine=engine, jobs=jobs, algorithms=algorithms)
    job_id, = ContinuationCommandService(engine).create_chapter_job(
        book_id=book_id, idempotency_key="auto-quality-chapter",
    )["jobIds"]
    fence = jobs.claim_next(worker_epoch_id=platform["epoch_id"])
    while (step := jobs.next_step(fence)) is not None:
        checkpoint = worker.handle(fence, step)
        if step["stepKind"] == "continuation_repair_image" and checkpoint.get("version") == 2:
            assert repaired == [2]
            break
    assert jobs.request_pause(job_id)["status"] == "paused"
    assert jobs.resume(job_id)["status"] == "queued"
    resumed = jobs.claim_next(worker_epoch_id=platform["epoch_id"])
    while (step := jobs.next_step(resumed)) is not None:
        worker.handle(resumed, step)
    assert jobs.finish_if_complete(resumed) == "completed"
    assert len(algorithms.image_prompts) == 6
    assert repaired == [2, 2, 2] + [3] * 5 + [5] * 5 + [6]
    assert reviewed == (
        [(1, False), (2, False), (2, True), (2, True), (2, True), (3, False)] + [(3, True)] * 5
        + [(4, False), (5, False), (6, False), (6, True)]
    )
    items = jobs.get_job(job_id)["items"]
    steps = items[0]["steps"]
    assert [(step["checkpoint"]["ordinal"], step["checkpoint"]["qualityError"]) for step in steps
            if step["checkpoint"].get("qualityError")] == [(4, "ReadTimeout")] + [(5, "ValueError")] * 5
    pages = repository.bootstrap(book_id=book_id)["project"]["pages"]
    assert [len(page["imageVersions"]) for page in pages] == [1, 4, 6, 1, 1, 2]
    assert [next(version["version"] for version in page["imageVersions"] if version["active"]) for page in pages] == [1, 4, 1, 1, 1, 1]
    assert pages[1]["imageVersions"][0]["automaticRepair"]
    assert pages[1]["imageVersions"][0]["editableDialogue"]
    assert pages[1]["imageVersions"][0]["guideUrl"] == pages[1]["imageVersions"][1]["guideUrl"]
    assert pages[1]["imageVersions"][0]["review"]["issues"] == []
    assert pages[2]["imageVersions"][0]["review"]["issues"][0]["severity"] == "blocking"
    assert pages[2]["reviewRedrawsRemaining"] == 0
    assert pages[5]["payload"]["continuityText"] == "用户在复审期间修改了分镜"
    assert pages[5]["imageVersions"][0]["review"]["issues"] == []


def test_continuation_outfit_search_keeps_known_source_ahead_of_text_matches():
    from src.backend_v2.insight.continuation_references import scene_source_numbers

    analyses = [{"pageNumber": number, "analysis": "巴士和浅蓝色车窗"} for number in range(1, 9)]
    assert scene_source_numbers(
        analyses, ["巴士上的浅蓝色长袖上衣"], 10, known_outfit_pages=[10, 10, 11],
    ) == [10, 8, 7, 6, 5, 4]


def test_continuation_orders_dialogue_and_repairs_only_reviewed_versions(storyboard_platform, monkeypatch):
    from src.backend_v2.insight.continuation import original_source_pages
    from src.backend_v2.insight.continuation_delivery import continuation_export_images, open_typesetting_chapter
    from src.backend_v2.storage.schema import jobs as job_table
    from src.backend_v2.transfer.commands import TransferCommandService

    platform = storyboard_platform
    engine = platform["engine"]
    book_id = str(platform["book"]["id"])
    InsightAnalysisCommandService(engine).create_analysis_job(
        command={"bookId": book_id, "scope": "full"}, idempotency_key="production-analysis",
    )
    assert _run_job(platform, FakeInsightAlgorithms()) == "completed"
    repository = ContinuationRepository(engine)
    project = repository.sync_latest(book_id=book_id, idempotency_key="production-sync")
    project_id = project["projectId"]
    project = repository.update_project(
        project_id=project_id, base_revision=project["revision"], idempotency_key="production-settings",
        config={"pageCount": 3, "styleReferencePages": 1, "direction": "", "editableDialogue": True},
    )
    with engine.connect() as connection:
        original, second = [item["assetId"] for item in original_source_pages(connection, book_id)]
    references = [
        {"kind": "location", "name": "盖章台", "scene": "市集", "assetId": second},
        {"kind": "prop", "name": "集章册", "scene": "", "assetId": original},
    ]
    project = repository.set_project_references(
        project_id=project_id, base_revision=project["revision"], idempotency_key="production-refs",
        asset_ids=[original], scene_refs=references,
    )
    project = repository.set_project_references(
        project_id=project_id, base_revision=project["revision"], idempotency_key="production-style-only",
        asset_ids=[original],
    )
    assert {item["name"] for item in project["sceneReferences"]} == {"盖章台", "集章册"}

    class OrderedAlgorithms(FakeContinuationAlgorithms):
        def generate_page(self, *, ordinal, **kwargs):
            return {
                **super().generate_page(ordinal=ordinal, **kwargs),
                "scene": "市集" if ordinal <= 2 else "车站",
                "readingOrder": "ltr" if ordinal <= 2 else "rtl",
                "panels": [
                    {"action": "人物拿起手册", "dialogue": [
                        {"speaker": "甲", "text": f"第{ordinal}页先盖章", "direction": "vertical",
                         "box": [105, 100, 260, 350]},
                        {"speaker": "乙", "text": "走吧", "direction": "horizontal",
                         "box": [550, 100, 825, 350]},
                    ]},
                    {"action": "人物指向门外", "dialogue": []},
                ],
            }

        def generate_image(self, *, prompt, reference_paths, config, size=None):
            assert config["imageEdit"]["model_name"] == "storyboard-image-model"
            assert not {"vlm", "chat", "embedding", "reranker", "imageGen"}.intersection(config)
            self.image_prompts.append(prompt)
            self.image_reference_paths.append(tuple(reference_paths))
            data = BytesIO()
            with Image.new("RGB", (64, 96), (30 * len(self.image_prompts), 100, 160)) as image:
                image.save(data, "PNG")
            return data.getvalue()

    jobs = JobQueueRepository(engine)
    algorithms = OrderedAlgorithms()
    worker = ContinuationWorkerService(data_root=platform["data_root"], engine=engine, jobs=jobs, algorithms=algorithms)
    commands = ContinuationCommandService(engine)

    def finish():
        fence = jobs.claim_next(worker_epoch_id=platform["epoch_id"])
        assert fence is not None
        checkpoints = []
        while (step := jobs.next_step(fence)) is not None:
            checkpoints.append(worker.handle(fence, step))
        assert jobs.finish_if_complete(fence) == "completed"
        return checkpoints

    commands.create_script_job(book_id=book_id, idempotency_key="production-script")
    finish()
    commands.create_pages_job(book_id=book_id, ordinals=None, idempotency_key="production-plan")
    finish()
    project = repository.bootstrap(book_id=book_id)["project"]
    assert project["pages"][0]["payload"]["dialogueText"] == "甲：第1页先盖章\n乙：走吧"
    assert [line["text"] for line in project["pages"][0]["payload"]["lettering"]] == ["第1页先盖章", "走吧"]
    assert [line["box"][0] for line in project["pages"][2]["payload"]["lettering"]] == [550, 105]
    for page in project["pages"][:2]:
        payload = deepcopy(page["payload"])
        if page["ordinal"] == 1:
            panel = payload["panels"][0]
            panel["frame"] = [35, 35, 965, 465]
            panel["figures"] = [{"character": "甲", "box": [280, 200, 480, 700], "facing": "left"}]
            panel["dialogue"][0]["box"] = [245, 105, 380, 240]
        repository.update_page(
            page_id=page["continuationPageId"], base_revision=page["revision"],
            idempotency_key=f"existing-layout-notes-{page['ordinal']}",
            payload={**payload, "storyText": "另起四格再说一次", "drawingNotes": "把乙挪到第四格"},
        )

    page = repository.bootstrap(book_id=book_id)["project"]["pages"][0]
    for order, left in (("rtl", 550), ("ltr", 245)):
        page = repository.update_page(
            page_id=page["continuationPageId"], base_revision=page["revision"],
            idempotency_key=f"production-reading-order-{order}", payload={**page["payload"], "readingOrder": order},
        )
        assert page["payload"]["panels"][0]["dialogue"][0]["box"][0] == left

    app = Flask("drawing-test")
    app.register_blueprint(create_insight_blueprint(engine=engine, data_root=platform["data_root"], profile=LOCAL_PROFILE))
    client = app.test_client()
    uri = f"/api/v2/insight/books/{book_id}/continuation/jobs"
    headers = {"Idempotency-Key": "production-editable"}
    draw = {"kind": "images", "ordinals": [1], "artDirection": "断续干笔，暗部用实黑"}
    response = client.post(uri, headers=headers, json=draw)
    assert response.status_code == 202
    assert client.post(uri, headers=headers, json=draw).get_json() == response.get_json()
    assert client.post(uri, headers=headers, json={**draw, "artDirection": "水彩"}).status_code == 409
    finish()
    assert algorithms.image_prompts[0].count(draw["artDirection"]) == 1
    assert "整页不生成对白文字" in algorithms.image_prompts[0]
    assert "第1页先盖章" not in algorithms.image_prompts[0]
    assert "给「甲」在 [245, 105, 380, 240] 留一个竖排的空白气泡" in algorithms.image_prompts[0]
    assert "1.2 在 [550, 100, 825, 350] 留一个横排的无尾空白框" in algorithms.image_prompts[0]
    assert algorithms.image_prompts[0].count("[245, 105, 380, 240]") == 1
    guide_path, *original_references = algorithms.image_reference_paths[0]
    with Image.open(guide_path) as guide:
        assert guide.getpixel((36, 100)) == (32, 32, 32)  # Moved panel edge.
        assert guide.getpixel((380, 615)) == (217, 68, 73)  # Figure crosses the panel edge.
        assert guide.getpixel((318, 194)) == (214, 240, 255)  # Moved bubble.
    repository.update_project(
        project_id=project_id, base_revision=project["revision"], idempotency_key="production-direct",
        config={**project["config"], "editableDialogue": False},
    )
    commands.create_images_job(book_id=book_id, ordinals=[2, 3], idempotency_key="production-direct-images")
    finish()
    page2_prompt, page3_prompt = algorithms.image_prompts[1:]
    assert "画格从左向右" in page2_prompt
    assert "第 1 个气泡（先读，靠画格左上方）" in page2_prompt
    assert "第 2 个气泡（接在上句后，同排时放在上一气泡右边）" in page2_prompt
    assert "第 1 个气泡（先读，靠画格右上方）" in page3_prompt
    assert "第 2 个气泡（接在上句后，同排时放在上一气泡左边）" in page3_prompt
    assert "第 1 个气泡（先读" not in algorithms.image_prompts[0]
    assert "全页恰好 2 格" in page2_prompt
    assert "把乙挪到第四格" not in page2_prompt and "另起四格再说一次" not in page2_prompt
    assert "把乙挪到第四格" not in algorithms.image_prompts[0]
    assert page2_prompt.index("第2页先盖章") < page2_prompt.index("走吧")
    assert page2_prompt.count("第2页先盖章") == 1
    assert "盖章台" in page2_prompt and "盖章台" not in page3_prompt
    assert draw["artDirection"] not in page2_prompt
    assert "集章册" in page2_prompt and "集章册" in page3_prompt
    assert "最后一张是同一场景" not in page2_prompt
    project = repository.bootstrap(book_id=book_id)["project"]
    page1, page2, page3 = project["pages"]
    page2_id = page2["continuationPageId"]
    current_page2 = page2["imageVersions"][0]
    drawn = page1["imageVersions"][0]
    assert drawn["artDirection"] == draw["artDirection"]
    assert drawn["referenceAssetIds"] == [drawn["guideUrl"].rsplit("/", 1)[1], original, second]
    assert "artDirection" not in current_page2
    assert page1["imageVersions"][0]["editableDialogue"] and not current_page2.get("editableDialogue", False)

    draft = deepcopy(page2["payload"])
    draft["panels"][0]["dialogue"][0]["text"] = "这句话属于新分镜"
    repository.update_page(page_id=page2_id, base_revision=page2["revision"], idempotency_key="production-change", payload=draft)
    verdicts = []
    blocker = {"severity": "blocking", "panel": 1, "observedLocation": "画面右下",
               "message": "缺了一句对白", "fix": "补上正确的第一句"}

    def review(images, *, image_roles, production_prompt, planned_panel_count, editable_dialogue, config):
        assert len(images) == len(image_roles) and image_roles[0].startswith("待检查画面")
        assert "这句话属于新分镜" not in production_prompt
        assert "把乙挪到第四格" not in production_prompt and planned_panel_count == 2
        verdicts.append((production_prompt, editable_dialogue))
        return [blocker] if "第2页先盖章" in production_prompt else []

    monkeypatch.setattr("src.backend_v2.insight.continuation.review_page", review)
    commands.create_review_job(book_id=book_id, ordinals=None, version=None, idempotency_key="production-review")
    with pytest.raises(InsightConflict, match="正在运行"):
        commands.create_review_job(book_id=book_id, ordinals=None, version=None, idempotency_key="production-review-duplicate")
    assert len(finish()) == 3
    assert [editable for _, editable in verdicts] == [True, False, False]
    with pytest.raises(InsightConflict, match="没有可按审片意见重绘"):
        commands.create_images_job(book_id=book_id, ordinals=[3], idempotency_key="production-no-repair", review_fixes=True)

    for run in range(5):
        commands.create_images_job(book_id=book_id, ordinals=None, idempotency_key=f"production-repair-{run}", review_fixes=True)
        assert len(finish()) == 1
    repaired = repository.bootstrap(book_id=book_id)["project"]["pages"][1]
    assert repaired["reviewRedrawsRemaining"] == 0
    assert next(version for version in repaired["imageVersions"] if version["active"])["assetId"] == current_page2["assetId"]
    assert algorithms.image_prompts[-1].count(blocker["fix"]) == 1
    assert "最后一张是待修画面" in algorithms.image_prompts[-1]
    assert "待修图位置：画面右下。目标为分镜第 1 格" in algorithms.image_prompts[-1]
    storage = AssetStorageService(platform["data_root"], engine)
    repair_source = storage.get_record(current_page2["assetId"])
    assert algorithms.image_reference_paths[-1][-1] == storage.resolve_relative_path(repair_source.relative_path)
    with pytest.raises(InsightConflict, match="没有可按审片意见重绘"):
        commands.create_images_job(book_id=book_id, ordinals=None, idempotency_key="production-over-cap", review_fixes=True)

    candidate = repaired["imageVersions"][0]["version"]
    commands.create_review_job(book_id=book_id, ordinals=[2], version=candidate, idempotency_key="production-review-candidate")
    assert finish()[0]["version"] == candidate
    repository.switch_image_version(continuation_page_id=page2_id, version=candidate, idempotency_key="production-adopt")
    finished = repository.bootstrap(book_id=book_id)["project"]
    unaffected = finished["pages"][2]["imageVersions"][0]
    assert unaffected["review"] == {"issues": [], "plannedPanelCount": 2}
    assert unaffected["assetId"] == page3["imageVersions"][0]["assetId"]

    delivery = open_typesetting_chapter(engine, platform["data_root"], book_id, page_ordinal=1)
    content = ContentRepository(engine)
    saved_dialogue = content.get_page_document(delivery["pageId"])
    # A chapter may mix independently lettered pages and complete raster artwork.
    items = content.get_chapter_review(delivery["chapterId"])["items"]
    assert items[0]["page"]["translatedUrl"]
    assert items[2]["page"]["translatedUrl"] == f'/api/v2/assets/{unaffected["assetId"]}'
    assert items[2]["page"]["isImageTranslation"]
    assert items[2]["page"]["renderedRevision"] == items[2]["page"]["documentRevision"]
    assert delivery["pendingDialoguePages"] == [1]
    assert [(row["payload"]["originalText"], row["payload"]["translatedText"]) for row in saved_dialogue["bubbles"]] == [
        ("第1页先盖章", ""), ("走吧", ""),
    ]
    assert repository.bootstrap(book_id=book_id)["project"]["pages"][0]["letteringPending"]
    commands.create_images_job(book_id=book_id, ordinals=[1], idempotency_key="production-first-baked")
    baked = finish()[0]
    repository.switch_image_version(continuation_page_id=page1["continuationPageId"], version=baked["version"],
                                    idempotency_key="production-adopt-baked")
    ink_page = open_typesetting_chapter(engine, platform["data_root"], book_id, page_ordinal=2)
    with engine.connect() as connection:
        assert continuation_export_images(connection, repository.project_by_book(book_id))[0]["assetId"] == baked["assetId"]
    preview = content.get_chapter_review(delivery["chapterId"])["items"][0]["page"]
    assert preview["translatedUrl"] == f'/api/v2/assets/{baked["assetId"]}'
    assert preview["isImageTranslation"]
    assert content.get_page_document(delivery["pageId"]) == saved_dialogue
    with pytest.raises(InsightConflict, match="采用含字画面"):
        open_typesetting_chapter(engine, platform["data_root"], book_id, page_ordinal=1)
    repository.switch_image_version(continuation_page_id=page1["continuationPageId"], version=1,
                                    idempotency_key="production-restore-editable")
    reopened = open_typesetting_chapter(engine, platform["data_root"], book_id, page_ordinal=1)
    assert content.get_page_document(reopened["pageId"]) == saved_dialogue
    assert content.get_chapter_review(delivery["chapterId"])["items"][0] == items[0]
    finished = repository.bootstrap(book_id=book_id)["project"]
    repository.update_project(
        project_id=project_id, base_revision=finished["revision"], idempotency_key="production-restore-lettering",
        config={**finished["config"], "editableDialogue": True},
    )
    commands.create_images_job(book_id=book_id, ordinals=[1], idempotency_key="production-baseline", composition_guide=False)
    finish()
    assert algorithms.image_reference_paths[-1] == tuple(original_references)
    assert "第 1 张是本页构图草图" not in algorithms.image_prompts[-1]
    finished = repository.bootstrap(book_id=book_id)["project"]
    assert not finished["pages"][0]["imageVersions"][0].get("guideUrl")
    guide_id = finished["pages"][0]["imageVersions"][-1]["guideUrl"].rsplit("/", 1)[1]
    commands.create_images_job(
        book_id=book_id, ordinals=[1], idempotency_key="production-redraw",
        redraw={"version": drawn["version"], "box": [180, 480, 640, 800], "instruction": "修整手势"},
    )
    finish()
    local = repository.bootstrap(book_id=book_id)["project"]["pages"][0]["imageVersions"][0]
    assert not local["active"]
    for key in ("artDirection", "referenceAssetIds", "guideUrl"):
        assert local[key] == drawn[key]
    jobs.clear_history()
    assert storage.collect_garbage(asset_ids={guide_id}, grace_seconds=0).marked == 0
    repository.switch_image_version(continuation_page_id=page1["continuationPageId"], version=baked["version"],
                                    idempotency_key="production-finish-baked")
    content.mutate_page_document(
        page_id=reopened["pageId"], base_revision=saved_dialogue["documentRevision"],
        mutations=[{"op": "patch", "bubbleId": saved_dialogue["bubbles"][0]["bubbleId"],
                    "clientMutationId": "old-lettering", "fields": {"translatedText": "旧版排字"}}],
        idempotency_key="old-lettering",
    )
    # Retouching a raster page adds an editor document without replacing its baked dialogue.
    ink = content.get_page_document(ink_page["pageId"])
    content.mutate_page_document(
        page_id=ink_page["pageId"], base_revision=ink["documentRevision"], mutations=[],
        layer_edits=[{"op": "paint", "newLayer": "补线", "points": [[1, 1], [3, 3]], "size": 2, "color": "#222222"}],
        idempotency_key="production-ink",
    )
    next_episode = repository.start_next_episode(book_id=book_id, base_revision=finished["revision"], idempotency_key="production-next")
    previous = json.loads(repository.project_by_book(book_id)["payload_json"])["previousEpisode"]
    assert "旧版排字" not in previous["ending"][0]["dialogueText"]
    assert "第1页先盖章" in previous["ending"][0]["dialogueText"]
    assert "第2页先盖章" in previous["ending"][1]["dialogueText"]
    assert "这句话属于新分镜" not in previous["ending"][1]["dialogueText"]
    assert next_episode["sceneReferences"] == finished["sceneReferences"]

    # Feedback for an earlier episode is delivered via its linked lettering chapter.
    accepted = TransferCommandService(data_root=platform["data_root"], engine=engine).create_export(
        chapter_id=delivery["chapterId"], export_format="pdf", page_ids=None,
        preserve_original_filenames=True, image_format="png", idempotency_key="archive-export",
    )
    with engine.connect() as connection:
        frozen = connection.scalar(select(job_table.c.config_json).where(job_table.c.id == accepted["jobIds"][0]))
    assert json.loads(frozen)["entries"][0]["assetId"] == baked["assetId"]


@pytest.mark.parametrize(("order", "left_edges"), [("rtl", [620, 80, 690, 50]), ("ltr", [80, 620, 690, 50])])
def test_continuation_lettering_follows_rows_within_each_panel(order, left_edges):
    from src.backend_v2.insight.continuation_production import page_panels

    boxes = [[80, 80, 200, 150], [690, 210, 840, 280], [620, 60, 800, 145]]
    panels = [
        {"action": "在站台", "dialogue": [
            {"speaker": "甲", "text": line, "direction": "vertical", "box": box}
            for line, box in zip(("先说", "再说", "第三句"), boxes, strict=True)
        ]},
        {"action": "车内", "dialogue": [
            {"speaker": "乙", "text": "下一格", "direction": "horizontal", "box": [50, 310, 240, 380]},
        ]},
    ]
    lines = [line for panel in page_panels(panels, reading_order=order) for line in panel["dialogue"]]
    assert [line["text"] for line in lines] == ["先说", "再说", "第三句", "下一格"]
    assert [line["box"][0] for line in lines] == left_edges


def test_continuation_review_rejects_unusable_model_responses():
    from src.backend_v2.insight.continuation_review import _validate_review

    assert _validate_review({"pages": [{"page_number": 1, "issues": []}]}, 3) == {"issues": []}
    with pytest.raises(ValueError, match="第 1 张图"):
        _validate_review({"pages": [{"page_number": 2, "issues": []}]}, 3)
    with pytest.raises(ValueError, match="等级、证据或处理意见"):
        _validate_review({"pages": [{"page_number": 1, "issues": [{"severity": "blocking", "fix": ""}]}]}, 3)
    expected = {"severity": "blocking", "message": "四叶回答错格", "fix": "把答话移到目标分镜",
                "observedLocation": "下格", "panel": 2}
    assert _validate_review({"pages": [{"page_number": 1, "issues": [expected]}]}, 3) == {"issues": [expected]}
    for panel in (0, 4, True, "2"):
        with pytest.raises(ValueError, match="分镜格号"):
            _validate_review({"pages": [{"page_number": 1, "issues": [{**expected, "panel": panel}]}]}, 3)
    with pytest.raises(ValueError, match="分镜格号"):
        _validate_review({"pages": [{"page_number": 1, "issues": [expected]}]}, 0)


def test_continuation_draw_resolves_outfits_and_visible_speakers_across_aliases(storyboard_platform):
    from src.backend_v2.insight.continuation import _image_targets

    engine = storyboard_platform["engine"]
    book_id = str(storyboard_platform["book"]["id"])
    InsightAnalysisCommandService(engine).create_analysis_job(
        command={"bookId": book_id, "scope": "full"}, idempotency_key="outfit-analysis",
    )
    assert _run_job(storyboard_platform, FakeInsightAlgorithms()) == "completed"
    repository = ContinuationRepository(engine)
    project = repository.sync_latest(book_id=book_id, idempotency_key="outfit-project")
    pid = project["projectId"]
    repository.create_character(
        project_id=pid, name="顾东", aliases=["小顾"], enabled=True, payload={}, idempotency_key="outfit-cast",
    )
    script = repository.update_script(
        project_id=pid, base_revision=0, content="演员换装", idempotency_key="outfit-script",
    )
    changes = [{"小顾": "西装"}, {"顾东": "衬衫"}, {"小顾": "风衣"}, {}]
    panel = {
        "action": "小顾候场",
        "figures": [{"character": "小顾", "box": [200, 220, 620, 900]}],
        "dialogue": [
            {"speaker": "顾东", "text": "到我了？", "direction": "vertical", "box": [720, 100, 880, 430]},
            {"speaker": "顾东（心声）", "text": "好紧张", "direction": "vertical", "box": [60, 100, 180, 390]},
        ],
    }
    repository.create_storyboards(
        project_id=pid, base_revision=project["revision"], script_revision=script["revision"],
        pages=[{"ordinal": i, "storyText": "候场", "continuityText": "", "characters": ["小顾"],
                "panels": [panel], "outfitChanges": outfit}
               for i, outfit in enumerate(changes, 1)], idempotency_key="outfit-boards",
    )
    with engine.connect() as connection:
        config = {"bookId": book_id, "projectConfig": {**project["config"], "editableDialogue": True},
                  "imageEdit": {"provider": "test"}}
        target, = _image_targets(connection, pid, config, selected=[4])
    assert "风衣" in target["prompt"] and "衬衫" not in target["prompt"]
    assert "1.1 给「小顾」" in target["prompt"]
    assert "1.2 在 [60, 100, 180, 390] 留一个竖排的无尾空白框" in target["prompt"]
    assert target["payload"]["panels"][0]["dialogue"][0]["speaker"] == "顾东"


def test_continuation_draw_positions_follow_actual_frames_and_their_guide_labels():
    from src.backend_v2.insight.continuation import _continuation_image_prompt

    panels = [
        {"frame": frame, "action": action, "dialogue": [], "figures": []}
        for frame, action in [
            ([570, 10, 990, 480], "推门"), ([10, 10, 540, 480], "回头"), ([10, 500, 990, 980], "定格"),
        ]
    ]
    page = {"panels": panels, "characters": [], "dialogueText": ""}
    prompt = _continuation_image_prompt(page, {}, with_guide=True)
    assert "P1（上右）：推门" in prompt and "P2（上左）：回头" in prompt and "P3（下）：定格" in prompt
    panels[0], panels[1] = panels[1], panels[0]
    page["readingOrder"] = "ltr"
    assert "P1（上左）：回头" in _continuation_image_prompt(page, {}, with_guide=True)
    assert "P1" not in _continuation_image_prompt(page, {})


def test_continuation_reaudits_legacy_images_on_the_canonical_plan():
    from src.backend_v2.insight.continuation import (
        _apply_review_repair, _continuation_image_prompt, _drawing_recipe, _review_basis, _reviewed_blockers,
    )

    legacy_notes = {
        "storyText": "旧画面原有说明", "dialogueText": "一花：准备出发。", "drawingNotes": "用原来的两格",
        "characters": ["一花"], "finalPrompt": "",
    }
    legacy_prompt = _continuation_image_prompt(legacy_notes, {})
    assert "旧画面原有说明" in legacy_prompt and "用原来的两格" in legacy_prompt
    target = {
        "ordinal": 8, "prompt": "固定为三格。四叶在分镜第 2 格回答。",
        "plannedPanelCount": 3, "referenceAssetIds": ["current-style"], "sceneAnchorPageId": "another-page",
    }
    issue = {"severity": "blocking", "panel": 2, "observedLocation": "画面下格",
             "message": "对白错格", "fix": "移到四叶所在的分镜"}
    source = {"version": 1, "asset_id": "legacy-artwork", "dialogue_layout_json": None,
              "generation_json": json.dumps({"prompt": "旧请求仍包含两套格号", "referenceAssetIds": ["old-style"],
                                             "imageSize": "1024x1536"}),
              "review_json": json.dumps({"issues": [{**issue, "panel": 4}]})}
    assert not _reviewed_blockers(source)
    recipe = _drawing_recipe(target, source)
    assert recipe["prompt"] == target["prompt"]
    assert recipe["referenceAssetIds"] == ["current-style"]
    assert recipe["imageSize"] == "1024x1536"
    source["review_json"] = json.dumps({"issues": [issue], "plannedPanelCount": 3, "basis": _review_basis(recipe)})
    with pytest.raises(InsightConflict, match="审片依据已变化"):
        _apply_review_repair({**target, "prompt": "后来改成两格。"}, source)
    _apply_review_repair(target, source)
    assert target["repairSource"] == "legacy-artwork" and target["repairIssues"] == [issue]
    assert "sceneAnchorPageId" not in target


def test_continuation_page_prompt_keeps_the_shared_direction_and_its_own_scene():
    from src.backend_v2.insight.continuation import _script_for_page

    script = "三人保持原有的配饰。\n\n第1页｜在站台等车。\n\n## 第 2 页：上车。\n\n第 3 页：下车。"
    assert _script_for_page(script, 2) == "三人保持原有的配饰。\n\n## 第 2 页：上车。"
    unstructured = "首日等车，次日回家。"
    assert _script_for_page(unstructured, 2) == unstructured


def test_continuation_typesetting_measures_authored_lines_only_on_first_import(insight_platform):
    from PIL import ImageDraw

    from src.backend_v2.editing.native import NativeEditor
    from src.backend_v2.insight.continuation_delivery import _insert_dialogue

    engine, root = insight_platform["engine"], insight_platform["data_root"]
    content = ContentRepository(engine)
    storage = AssetStorageService(root, engine)
    editor = NativeEditor(storage)
    stream = BytesIO()
    with Image.new("RGB", (600, 600), "grey") as art:
        ImageDraw.Draw(art).ellipse((70, 40, 395, 130), fill="white")
        art.save(stream, "PNG")
    imported, _ = ImageImportService(data_root=root, repository=content, storage=storage).import_page(
        chapter_id=insight_platform["chapter"]["id"], logical_path="art.png",
        text_style=dict(DEFAULT_TEXT_STYLE), upload=BytesIO(stream.getvalue()), idempotency_key="art",
    )
    page_id = imported["page"]["id"]
    layout = [
        {"text": "一\n二\n三\n四", "direction": "horizontal", "box": [110, 60, 670, 220]},
        {"text": "未定位", "direction": "vertical", "box": [660, 500, 800, 760]},
    ]
    with engine.begin() as connection:
        source = connection.scalar(select(page_assets.c.asset_id).where(
            page_assets.c.page_id == page_id, page_assets.c.role == "source",
        ))
        version = dict(asset_id=source, dialogue_layout_json=json.dumps(layout), reading_order="rtl")
        _insert_dialogue(connection, editor, page_id, version)
    document = content.get_page_document(page_id)
    placed, pending = (item["payload"] for item in document["bubbles"])
    assert placed["translatedText"] == layout[0]["text"]
    assert 0 < placed["fontSize"] * 4 <= placed["coords"][3] - placed["coords"][1] + 1
    assert pending["translatedText"] == "" and pending["originalText"] == "未定位"
    with engine.begin() as connection:
        _insert_dialogue(connection, editor, page_id, version)
    assert content.get_page_document(page_id) == document


def test_continuation_dialogue_aligns_to_drawn_balloons_without_crossing_rows(tmp_path):
    from PIL import ImageDraw

    from src.backend_v2.insight.continuation_artwork import fit_lettering_to_artwork

    source = tmp_path / "balloons.png"
    with Image.new("RGB", (240, 240), "steelblue") as art:
        draw = ImageDraw.Draw(art)
        draw.ellipse((153, 20, 218, 77), fill="white")
        draw.ellipse((25, 158, 90, 216), fill="white")
        draw.rectangle((0, 85, 239, 92), fill="white")
        art.save(source)
    upper, lower = fit_lettering_to_artwork(source, [
        {"box": [280, 120, 530, 300]}, {"box": [120, 680, 400, 880]},
    ])
    assert 153 < upper[0] < upper[2] < 218 and 20 < upper[1] < upper[3] < 77
    assert 25 < lower[0] < lower[2] < 90 and 158 < lower[1] < lower[3] < 216


@pytest.mark.parametrize("has_balloon", [False, True])
def test_continuation_dialogue_ignores_small_highlights_in_planned_box(tmp_path, has_balloon):
    from PIL import ImageDraw

    from src.backend_v2.insight.continuation_artwork import fit_lettering_to_artwork

    source = tmp_path / "highlights.png"
    with Image.new("RGB", (600, 600), "grey") as art:
        draw = ImageDraw.Draw(art)
        draw.ellipse((206, 111, 250, 149), fill="white")
        if has_balloon:
            draw.ellipse((148, 162, 384, 255), fill="white")
        art.save(source)
    [box] = fit_lettering_to_artwork(source, [{"box": [200, 160, 600, 320]}])
    if has_balloon:
        assert 162 < box[1] < box[3] < 255
    else:
        assert box is None


def test_continuation_dialogue_does_not_anchor_a_short_line_in_a_large_reflowed_box(tmp_path):
    from PIL import ImageDraw

    from src.backend_v2.insight.continuation_artwork import fit_lettering_to_artwork

    source = tmp_path / "reflow.png"
    with Image.new("RGB", (600, 600), "grey") as art:
        draw = ImageDraw.Draw(art)
        for y in (200, 400):
            draw.rectangle((0, y - 3, 599, y + 3), fill="white")
        for box in ((342, 23, 460, 130), (35, 219, 185, 345), (427, 492, 505, 560)):
            draw.ellipse(box, fill="white")
        art.save(source)
    lines = [{"box": [550, 70, 750, 230]}, {"box": [80, 180, 230, 280]}, {"box": [125, 420, 213, 500]}]
    first, second, third = fit_lettering_to_artwork(source, lines)
    assert first[3] < 130 and 219 < second[1] < 345 and third[1] > 492


def test_continuation_dialogue_follows_balloons_shifted_within_panels(tmp_path):
    from PIL import ImageDraw

    from src.backend_v2.insight.continuation_artwork import fit_lettering_to_artwork

    source = tmp_path / "shifted-balloons.png"
    balloons = [(left, top, left + 180, top + 110) for top in (30, 330, 630) for left in (35, 390)]
    with Image.new("RGB", (600, 900), "steelblue") as art:
        draw = ImageDraw.Draw(art)
        for box in balloons:
            draw.ellipse(box, fill="white")
        for separator in (300, 600):
            draw.rectangle((0, separator - 3, 599, separator + 3), fill="white")
        art.save(source)
    lines = [
        {"box": [left, top, left + 260, top + 90]}
        for top in (220, 550, 880) for left in (80, 665)
    ]
    for actual, balloon in zip(fit_lettering_to_artwork(source, lines), balloons, strict=True):
        x, y, right, bottom = balloon
        assert x < actual[0] < actual[2] < right and y < actual[1] < actual[3] < bottom


@pytest.mark.parametrize("ambiguous", [False, True])
def test_continuation_dialogue_recovers_an_unambiguous_shifted_balloon(tmp_path, ambiguous):
    from PIL import ImageDraw

    from src.backend_v2.insight.continuation_artwork import fit_lettering_to_artwork

    source = tmp_path / "shifted-left-balloon.png"
    size = (600, 900)
    left_balloon = (26, 620, 119, 760)
    right_balloon = (427, 622, 525, 772)
    with Image.new("RGB", size, "steelblue") as art:
        draw = ImageDraw.Draw(art)
        draw.rectangle((0, 316, 599, 323), fill="white")
        draw.ellipse(left_balloon, fill="white")
        draw.ellipse(right_balloon, fill="white")
        draw.ellipse((205, 620, 298, 760) if ambiguous else (232, 650, 272, 690), fill="white")
        art.save(source)
    planned = [200, 630, 340, 750]
    left, right = fit_lettering_to_artwork(source, [{"box": planned}, {"box": [715, 685, 855, 840]}])
    if ambiguous:
        assert left is None
    else:
        assert left_balloon[0] < left[0] < left[2] < left_balloon[2]
        assert left_balloon[1] < left[1] < left[3] < left_balloon[3]
    assert right_balloon[0] < right[0] < right[2] < right_balloon[2]


@pytest.mark.parametrize("reading_order", ["rtl", "ltr"])
def test_continuation_dialogue_recovers_reading_order_after_panels_reflow(tmp_path, reading_order):
    from PIL import ImageDraw

    from src.backend_v2.insight.continuation_artwork import fit_lettering_to_artwork

    source = tmp_path / "reflowed-panels.png"
    with Image.new("RGB", (600, 900), "steelblue") as art:
        draw = ImageDraw.Draw(art)
        for center in (295, 589):
            draw.rectangle((0, center - 4, 599, center + 4), fill="white")
        for box in ((425, 67, 533, 222), (170, 370, 282, 500), (423, 650, 519, 812), (67, 658, 162, 850)):
            draw.ellipse(box, fill="white")
        art.save(source)

    lines = [{"box": [725, 90, 885, 225]}, {"box": [150, 110, 300, 270]},
             {"box": [680, 420, 856, 560]}, {"box": [110, 440, 270, 585]}]
    first, second, third, fourth = fit_lettering_to_artwork(source, lines, reading_order=reading_order)
    assert first[1] < 222 and 370 < second[1] < 500
    assert third[1] > 650 and fourth[1] > 650
    assert (third[0] > fourth[0]) == (reading_order == "rtl")


def test_continuation_dialogue_gives_each_balloon_at_most_one_line(tmp_path):
    from PIL import ImageDraw

    from src.backend_v2.insight.continuation_artwork import fit_lettering_to_artwork

    source = tmp_path / "crowded-balloons.png"
    balloons = [(60, 54, 360, 456), (408, 80, 650, 434), (670, 111, 900, 478)]
    with Image.new("RGB", (1000, 900), "steelblue") as art:
        draw = ImageDraw.Draw(art)
        for box in balloons:
            draw.ellipse(box, fill="white")
        art.save(source)
    lines = [
        {"box": [70, 105, 196, 501]},
        {"box": [230, 102, 355, 400]},
        {"box": [392, 102, 518, 412]},
    ]
    for actual, balloon in zip(fit_lettering_to_artwork(source, lines, reading_order="ltr"), balloons, strict=True):
        x, y, right, bottom = balloon
        assert x < actual[0] < actual[2] < right and y < actual[1] < actual[3] < bottom


def test_continuation_dialogue_fits_balloon_body_with_a_long_tail(tmp_path):
    from PIL import ImageDraw

    from src.backend_v2.insight.continuation_artwork import fit_lettering_to_artwork

    source = tmp_path / "long-tail-balloon.png"
    with Image.new("RGB", (640, 480), "steelblue") as art:
        draw = ImageDraw.Draw(art)
        draw.ellipse((380, 40, 590, 205), fill="white")
        draw.polygon([(410, 127), (435, 173), (90, 218)], fill="white")
        art.save(source)
    [box] = fit_lettering_to_artwork(source, [{"box": [570, 160, 930, 510]}])
    assert 380 < box[0] < box[2] < 590 and 40 < box[1] < box[3] < 205
