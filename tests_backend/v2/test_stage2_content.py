from __future__ import annotations

from datetime import datetime
from io import BytesIO
import json
from pathlib import Path
import uuid

from PIL import Image, ImageFont
import pytest
from sqlalchemy import insert, select, update

from src.backend_v2.api.app import ApiSettings, create_api_app
from src.backend_v2.content.image_import import ImageImportService, ImportSafetyLimits
from src.backend_v2.content.page_style import apply_automatic_colors, resolve_new_page_style, rgb_to_hex
from src.backend_v2.content.repository import (
    ContentConflict,
    ContentLocked,
    ContentRepository,
    IdempotencyConflict,
)
from src.backend_v2.content.translation_constraints import (
    empty_translation_constraints,
    validate_translation_constraints,
)
from src.backend_v2.runtime_identity import RuntimeIdentity
from src.backend_v2.rendering.fonts import (
    materialize_render_payloads,
    resolve_font_path,
)
from src.backend_v2.runtime_profile import PROFILE_ENV
from src.backend_v2.settings.resolver import SettingsResolver
from src.backend_v2.storage.assets import AssetQuotaExceeded, AssetStorageService
from src.backend_v2.storage.font_files import (
    bundled_font_files,
    font_path,
)
from src.backend_v2.storage.database import create_sqlite_engine
from src.backend_v2.storage.platform_repositories import (
    ProviderSettingMutation,
    RevisionConflict,
    SettingMutation,
    SettingsRepository,
)
from src.backend_v2.storage.defaults import (
    DEFAULT_FONT_ID,
    DEFAULT_TEXT_STYLE,
    default_translation_settings,
)
from src.backend_v2.storage.schema import (
    app_settings,
    assets,
    books,
    bubbles,
    chapter_write_locks,
    chapters,
    fonts,
    jobs,
    metadata,
    operations,
    page_assets,
    pages,
    platform_config,
    translation_constraints,
)
from src.backend_v2.storage.seeding import seed_system_records
from src.backend_v2.storage.seeding import QUICK_WORKSPACE_BOOK_ID
from src.core.config_models import BubbleState
from tests_backend.v2.online_model_fixture import add_model_card


def _stored_job_progress(status: str = "queued") -> str:
    return json.dumps(
        {
            "executionMode": "sequential",
            "jobStatus": status,
            "totalItems": 0,
            "completedItems": 0,
            "failedItems": 0,
            "skippedItems": 0,
            "cancelledItems": 0,
            "pools": [],
        },
        separators=(",", ":"),
    )


@pytest.fixture()
def content_platform(tmp_path: Path):
    data_root = tmp_path / "data-v2"
    data_root.mkdir()
    engine = create_sqlite_engine(data_root / "saber.sqlite3")
    metadata.create_all(engine)
    seed_system_records(engine)
    repository = ContentRepository(engine)
    book = repository.create_book(title="Book")
    chapter = repository.create_chapter(book_id=str(book["id"]), title="Chapter")
    storage = AssetStorageService(data_root, engine)
    importer = ImageImportService(
        data_root=data_root,
        repository=repository,
        storage=storage,
    )
    try:
        yield data_root, engine, repository, storage, importer, book, chapter
    finally:
        engine.dispose()


def _image_bytes(
    size: tuple[int, int],
    *,
    image_format: str = "PNG",
    color: tuple[int, int, int] = (20, 40, 60),
) -> bytes:
    output = BytesIO()
    with Image.new("RGB", size, color) as image:
        image.save(output, format=image_format)
    return output.getvalue()


def _bubble_fields(**overrides: object) -> dict[str, object]:
    payload = BubbleState().to_dict()
    payload.pop("fontFamily")
    payload.pop("autoTextDirection")
    payload.update(overrides)
    return payload


def test_large_image_policy_has_no_byte_or_pixel_dimension_gate() -> None:
    limits = ImportSafetyLimits()

    assert Image.MAX_IMAGE_PIXELS is None
    assert not hasattr(limits, "max_image_bytes")
    assert not hasattr(limits, "max_container_bytes")
    assert not hasattr(limits, "max_expanded_bytes")
    assert not hasattr(limits, "max_archive_entries")
    assert not hasattr(limits, "max_container_pages")
    assert not hasattr(limits, "max_html_bytes")


def test_public_image_upload_stops_at_the_current_asset_budget(
    content_platform,
    monkeypatch,
) -> None:
    data_root, engine, repository, storage, _importer, _book, _chapter = (
        content_platform
    )
    with engine.begin() as connection:
        connection.execute(
            update(platform_config)
            .where(platform_config.c.singleton_id == 1)
            .values(asset_quota_bytes=128)
        )
    monkeypatch.setenv(PROFILE_ENV, "public")
    importer = ImageImportService(
        data_root=data_root,
        repository=repository,
        storage=storage,
        limits=ImportSafetyLimits(stream_chunk_bytes=256),
    )
    source = BytesIO(b"x" * 1024)

    with pytest.raises(AssetQuotaExceeded):
        importer.publish_standalone_image(source)

    assert source.tell() == 256
    assert not list((data_root / "temp" / "imports").glob("*.upload"))


def test_local_image_upload_ignores_the_public_asset_budget(
    content_platform,
    monkeypatch,
) -> None:
    data_root, engine, repository, storage, _importer, _book, _chapter = (
        content_platform
    )
    with engine.begin() as connection:
        connection.execute(
            update(platform_config)
            .where(platform_config.c.singleton_id == 1)
            .values(asset_quota_bytes=1)
        )
    monkeypatch.setenv(PROFILE_ENV, "local")
    importer = ImageImportService(
        data_root=data_root,
        repository=repository,
        storage=storage,
        limits=ImportSafetyLimits(stream_chunk_bytes=64),
    )
    payload = _image_bytes((20, 20))
    source, thumbnail = importer.publish_standalone_image(BytesIO(payload))

    assert source.byte_size == len(payload)
    assert thumbnail.byte_size > 1


@pytest.mark.parametrize(
    "value",
    [None, [], [0, 0], [0, 0, 0, 0], [0, 0, "0"], [0, 0, True], [-1, 0, 0]],
)
def test_rgb_color_rejects_malformed_algorithm_results(value: object) -> None:
    with pytest.raises(ValueError, match="RGB color"):
        rgb_to_hex(value)


def test_font_resolution_rejects_an_unknown_v2_font(content_platform) -> None:
    _data_root, engine, _repository, storage, _importer, _book, _chapter = (
        content_platform
    )
    with engine.connect() as connection:
        with pytest.raises(LookupError, match="font not found"):
            resolve_font_path(connection, storage, str(uuid.uuid4()))


def test_bundled_font_id_resolves_to_a_renderable_resource(content_platform) -> None:
    _data_root, engine, _repository, storage, _importer, _book, _chapter = (
        content_platform
    )
    bundled = next(
        font for font in bundled_font_files() if font.path.name == "ALGER.TTF"
    )
    with engine.connect() as connection:
        resolved = resolve_font_path(connection, storage, bundled.id)

    assert Path(resolved).samefile(storage.data_root / bundled.relative_path)
    assert ImageFont.truetype(resolved, 16).getbbox("A") is not None


def test_font_resolver_rejects_non_catalog_paths(tmp_path) -> None:
    with pytest.raises(ValueError):
        font_path(tmp_path, "fonts/shared/../outside.ttf", None)


def _import(
    _repository: ContentRepository,
    importer: ImageImportService,
    *,
    chapter_id: str,
    payload: bytes,
    logical_path: str,
    key: str,
    text_style: dict[str, object] | None = None,
):
    return importer.import_page(
        chapter_id=chapter_id,
        logical_path=logical_path,
        text_style=(
            dict(DEFAULT_TEXT_STYLE)
            if text_style is None
            else text_style
        ),
        upload=BytesIO(payload),
        idempotency_key=key,
    )


def test_server_info_uses_the_configured_v2_api_port(content_platform) -> None:
    data_root, engine, *_rest = content_platform
    app = create_api_app(
        ApiSettings(
            data_root=data_root,
            identity=RuntimeIdentity(
                epoch_id="test-api",
                epoch_token="test-token",
                test_mode=True,
            ),
            engine=engine,
            host="0.0.0.0",
            port=5123,
        )
    )

    response = app.test_client().get("/api/v2/system/server-info")

    assert response.status_code == 200
    payload = response.get_json()
    assert payload["host"] == "0.0.0.0"
    assert payload["port"] == 5123
    assert payload["lanUrl"].endswith(":5123")


def test_server_info_does_not_advertise_lan_when_bound_to_loopback(
    content_platform,
) -> None:
    data_root, engine, *_rest = content_platform
    app = create_api_app(
        ApiSettings(
            data_root=data_root,
            identity=RuntimeIdentity(
                epoch_id="loopback-server-info-api",
                epoch_token="test-token",
                test_mode=True,
            ),
            engine=engine,
            host="127.0.0.1",
            port=5123,
        )
    )
    try:
        response = app.test_client().get("/api/v2/system/server-info")
    finally:
        app.extensions["saber_v2_runtime"].close()

    assert response.status_code == 200
    assert response.get_json()["lanUrl"] is None


def test_book_creation_rejects_retired_request_fields(content_platform) -> None:
    data_root, engine, *_rest = content_platform
    app = create_api_app(
        ApiSettings(
            data_root=data_root,
            identity=RuntimeIdentity(
                epoch_id="test-strict-book-api",
                epoch_token="test-token",
                test_mode=True,
            ),
            engine=engine,
        )
    )
    try:
        client = app.test_client()
        response = client.post(
            "/api/v2/books",
            headers={"Idempotency-Key": "book-with-retired-field"},
            json={"title": "Book", "description": "retired"},
        )
        multipart_response = client.post(
            "/api/v2/books",
            headers={"Idempotency-Key": "book-with-retired-form-field"},
            data={"title": "Book", "description": "retired"},
            content_type="multipart/form-data",
        )
    finally:
        app.extensions["saber_v2_runtime"].close()

    assert response.status_code == 422
    assert "description" in response.get_data(as_text=True)
    assert multipart_response.status_code == 422
    assert "form.description" in multipart_response.get_data(as_text=True)


def test_content_name_commands_reject_non_string_values(content_platform) -> None:
    data_root, engine, repository, _storage, _importer, book, chapter = (
        content_platform
    )
    tag = repository.create_tag(name="Strict", color="#4466aa")
    app = create_api_app(
        ApiSettings(
            data_root=data_root,
            identity=RuntimeIdentity(
                epoch_id="test-strict-content-names",
                epoch_token="test-token",
                test_mode=True,
            ),
            engine=engine,
        )
    )
    try:
        client = app.test_client()
        responses = [
            client.post(
                "/api/v2/books",
                headers={"Idempotency-Key": "invalid-book-title-type"},
                json={"title": 123},
            ),
            client.post(
                f"/api/v2/books/{book['id']}/chapters",
                headers={"Idempotency-Key": "invalid-chapter-title-type"},
                json={"title": 123},
            ),
            client.put(
                f"/api/v2/chapters/{chapter['id']}",
                headers={"Idempotency-Key": "invalid-chapter-update-type"},
                json={"title": 123},
            ),
            client.post(
                "/api/v2/tags",
                headers={"Idempotency-Key": "invalid-tag-name-type"},
                json={"name": 123, "color": "#4466aa"},
            ),
            client.put(
                f"/api/v2/tags/{tag['id']}",
                headers={"Idempotency-Key": "invalid-tag-color-type"},
                json={"name": "Strict", "color": 123},
            ),
        ]
    finally:
        app.extensions["saber_v2_runtime"].close()

    assert [response.status_code for response in responses] == [422] * 5


def test_book_detail_and_list_serialize_sqlite_timestamps_as_utc(content_platform) -> None:
    _data_root, engine, repository, _storage, _importer, book, _chapter = (
        content_platform
    )
    with engine.begin() as connection:
        connection.execute(
            update(books).where(books.c.id == book["id"]).values(
                created_at=datetime(2026, 9, 24, 11, 31, 18),
                updated_at=datetime(2026, 9, 25, 0, 15, 30),
            )
        )

    summary = next(
        item for item in repository.list_books() if item["id"] == book["id"]
    )
    detail = repository.get_book(str(book["id"]))

    for result in (summary, detail):
        assert result["createdAt"] == "2026-09-24T11:31:18Z"
        assert result["updatedAt"] == "2026-09-25T00:15:30Z"


def test_book_search_matches_titles_and_tag_names(content_platform) -> None:
    _data_root, _engine, repository, _storage, _importer, _book, _chapter = (
        content_platform
    )
    fantasy = repository.create_tag(name="Fantasy", color="#4466aa")
    tagged = repository.create_book(
        title="Unrelated title",
        tag_ids=[str(fantasy["id"])],
    )
    titled = repository.create_book(title="Fantasy collection")

    matched_ids = {
        str(book["id"])
        for book in repository.list_books(search="fAnTaSy")
    }

    assert matched_ids == {str(tagged["id"]), str(titled["id"])}


def test_book_update_only_changes_fields_present_in_the_request(
    content_platform,
) -> None:
    data_root, engine, repository, _storage, _importer, book, _chapter = (
        content_platform
    )
    tag = repository.create_tag(name="Fantasy", color="#4466aa")
    app = create_api_app(
        ApiSettings(
            data_root=data_root,
            identity=RuntimeIdentity(
                epoch_id="test-partial-book-update",
                epoch_token="test-token",
                test_mode=True,
            ),
            engine=engine,
        )
    )
    try:
        client = app.test_client()
        response = client.put(
            f"/api/v2/books/{book['id']}",
            headers={"Idempotency-Key": "partial-book-update"},
            json={"tagIds": [tag["id"]]},
        )
        empty_response = client.put(
            f"/api/v2/books/{book['id']}",
            headers={"Idempotency-Key": "empty-book-update"},
            json={},
        )
        invalid_title_response = client.put(
            f"/api/v2/books/{book['id']}",
            headers={"Idempotency-Key": "invalid-book-title"},
            json={"title": 123},
        )
    finally:
        app.extensions["saber_v2_runtime"].close()

    assert response.status_code == 200
    updated = response.get_json()
    assert updated["title"] == book["title"]
    assert [item["name"] for item in updated["tags"]] == ["Fantasy"]
    assert empty_response.status_code == 422
    assert invalid_title_response.status_code == 422


def test_tag_rename_conflict_is_reported_as_a_domain_conflict(content_platform) -> None:
    _data_root, _engine, repository, _storage, _importer, _book, _chapter = (
        content_platform
    )
    first = repository.create_tag(name="First", color="#4466aa")
    repository.create_tag(name="Second", color="#aa6644")

    with pytest.raises(ContentConflict, match="tag name already exists"):
        repository.update_tag(
            tag_id=str(first["id"]),
            name="Second",
            color="#ffffff",
        )


def test_page_operation_rejects_client_payload(content_platform) -> None:
    data_root, engine, repository, _storage, importer, _book, chapter = (
        content_platform
    )
    imported, _replayed = _import(
        repository,
        importer,
        chapter_id=str(chapter["id"]),
        payload=_image_bytes((24, 24)),
        logical_path="strict-operation.png",
        key="strict-operation-page",
    )
    app = create_api_app(
        ApiSettings(
            data_root=data_root,
            identity=RuntimeIdentity(
                epoch_id="test-strict-operation-api",
                epoch_token="test-token",
                test_mode=True,
            ),
            engine=engine,
        )
    )
    try:
        client = app.test_client()
        response = client.post(
            f"/api/v2/pages/{imported['page']['id']}/operations",
            headers={"Idempotency-Key": "operation-with-client-payload"},
            json={
                "kind": "page_ocr",
                "baseRevision": 1,
                "payload": {},
            },
        )
        coerced_revision = client.post(
            f"/api/v2/pages/{imported['page']['id']}/operations",
            headers={"Idempotency-Key": "operation-string-revision"},
            json={"kind": "page_detect", "baseRevision": "1"},
        )
        coerced_kind = client.post(
            f"/api/v2/pages/{imported['page']['id']}/operations",
            headers={"Idempotency-Key": "operation-numeric-kind"},
            json={"kind": 7, "baseRevision": 1},
        )
        nullable_bubble = client.post(
            f"/api/v2/pages/{imported['page']['id']}/operations",
            headers={"Idempotency-Key": "operation-null-bubble"},
            json={
                "kind": "page_detect",
                "baseRevision": 1,
                "bubbleId": None,
            },
        )
    finally:
        app.extensions["saber_v2_runtime"].close()

    assert response.status_code == 422
    assert "payload" in response.get_data(as_text=True)
    assert coerced_revision.status_code == 422
    assert coerced_kind.status_code == 422
    assert nullable_bubble.status_code == 422


def test_translation_bootstrap_includes_backend_owned_runtime_configuration(
    content_platform,
) -> None:
    data_root, engine, _repository, _storage, _importer, book, chapter = (
        content_platform
    )
    app = create_api_app(
        ApiSettings(
            data_root=data_root,
            identity=RuntimeIdentity(
                epoch_id="test-bootstrap-api",
                epoch_token="test-token",
                test_mode=True,
            ),
            engine=engine,
        )
    )

    response = app.test_client().get(
        "/api/v2/translation/bootstrap",
        query_string={
            "bookId": str(book["id"]),
            "chapterId": str(chapter["id"]),
        },
    )

    assert response.status_code == 200
    payload = response.get_json()
    assert payload["book"]["id"] == str(book["id"])
    assert payload["chapter"]["id"] == str(chapter["id"])

    settings_by_domain = {
        item["domain"]: item for item in payload["settings"]["settings"]
    }
    assert {
        "translation",
        "text_style_defaults",
        "workflow_preferences",
        "export_preferences",
    } <= settings_by_domain.keys()
    translation = settings_by_domain["translation"]
    assert translation["revision"] == 1
    assert translation["payload"]["translation"]["provider"]
    assert "textStyle" not in translation["payload"]
    assert translation["payload"]["pluginAgent"]["provider"]
    assert settings_by_domain["text_style_defaults"]["payload"]["fontFamily"]

    workflow = settings_by_domain["workflow_preferences"]["payload"]
    assert workflow == {
        "rememberWorkflowModeEnabled": False,
        "lastWorkflowMode": "translate-current",
    }
    assert settings_by_domain["export_preferences"]["payload"] == {
        "preserveOriginalFilenames": False,
        "imageFormat": "jpeg",
    }
    assert payload["fonts"] == [
        {
            "isDefault": font.id == DEFAULT_FONT_ID,
            "displayName": font.display_name,
            "id": font.id,
            "scope": "shared",
        }
        for font in bundled_font_files()
    ]
    assert {item["type"] for item in payload["prompts"]} == {
        "translate",
        "textbox",
    }
    assert all(item["isFactoryDefault"] for item in payload["prompts"])


def test_new_page_style_rejects_invalid_setting_values(content_platform) -> None:
    _root, engine, _repository, _storage, _importer, _book, _chapter = (
        content_platform
    )
    with engine.begin() as connection:
        connection.execute(
            update(app_settings)
            .where(app_settings.c.domain == "text_style_defaults")
            .values(payload_json='{"fontFamily": false}')
        )

    with engine.connect() as connection:
        with pytest.raises(ValueError):
            resolve_new_page_style(connection)


def test_chapter_settings_memory_is_cas_scoped_and_rejects_style_or_secrets(
    content_platform,
) -> None:
    _root, engine, repository, _storage, _importer, book, chapter = (
        content_platform
    )
    chapter_id = str(chapter["id"])
    settings = SettingsRepository(engine)
    card = add_model_card(settings, "openai", "chapter-model", "text", api_key="chapter-secret")
    payload = {
        "ocrEngine": "paddle_ocr",
        "targetLanguage": "zh",
        "parallel": {"enabled": True, "deepLearningLockSize": 2},
        "translation": {"provider": card},
    }
    updated = repository.update_chapter_settings_memory(
        chapter_id=chapter_id,
        base_revision=1,
        payload=payload,
    )
    assert updated == {
        "chapterId": chapter_id,
        "revision": 2,
        "payload": payload,
    }
    bootstrap = repository.translation_bootstrap(
        book_id=str(book["id"]),
        chapter_id=chapter_id,
    )
    assert bootstrap["chapter"]["settingsMemory"] == payload
    assert bootstrap["chapter"]["settingsMemoryRevision"] == 2
    frozen = SettingsResolver(engine).resolve_translation(
        chapter_id=chapter_id, command={"mode": "standard", "executionMode": "sequential", "skipCompleted": False},
    )["translation"]
    assert frozen["model_name"] == "chapter-model"
    assert settings.resolve_secret(frozen["credentialVersionId"]) == {"api_key": "chapter-secret"}
    with pytest.raises(ValueError, match="调用能力"):
        repository.update_chapter_settings_memory(
            chapter_id=chapter_id, base_revision=2, payload={"aiVisionOcr": {"provider": card}},
        )

    with pytest.raises(ContentConflict):
        repository.update_chapter_settings_memory(
            chapter_id=chapter_id,
            base_revision=1,
            payload={"ocrEngine": "paddleocr_vl"},
        )
    with pytest.raises(ValueError, match="unsupported fields"):
        repository.update_chapter_settings_memory(
            chapter_id=chapter_id,
            base_revision=2,
            payload={"textStyle": {"fontSize": 42}},
        )
    with pytest.raises(ValueError, match="apiKey"):
        repository.update_chapter_settings_memory(
            chapter_id=chapter_id,
            base_revision=2,
            payload={
                "translation": {
                    "provider": "custom",
                    "apiKey": "must-not-be-stored",
                }
            },
        )
    for field in ("inlineAlign", "blockAlign"):
        with pytest.raises(ValueError, match=field):
            repository.update_chapter_settings_memory(
                chapter_id=chapter_id,
                base_revision=2,
                payload={"translation": {field: "start"}},
            )
    with pytest.raises(ValueError, match="translation.textDetector is invalid"):
        repository.update_chapter_settings_memory(
            chapter_id=chapter_id,
            base_revision=2,
            payload={"textDetector": "browser-only-fallback"},
        )


def test_settings_save_accepts_model_defaults_initialized_by_chapter_memory(content_platform) -> None:
    _root, engine, repository, _storage, _importer, _book, chapter = content_platform
    settings = SettingsRepository(engine)
    card = add_model_card(settings, "openai", "chapter-model", "text", api_key="chapter-secret")
    document = settings.load(domains=("translation",))
    selected = document["settings"][0]
    assert document["providerSettings"] == []

    repository.update_chapter_settings_memory(
        chapter_id=str(chapter["id"]), base_revision=1, payload={"translation": {"provider": card}},
    )
    selected["payload"]["translation"]["provider"] = card
    mutation = ProviderSettingMutation("translation", card, {"translationMode": "single"}, 0)
    settings.save_transaction(
        settings=(SettingMutation("translation", selected["payload"], selected["revision"]),),
        providers=(mutation,),
    )
    saved = settings.load(domains=("translation",))
    assert saved["settings"][0]["payload"]["translation"]["onlineModelId"] == card
    assert saved["settings"][0]["payload"]["translation"]["translationMode"] == "single"
    with pytest.raises(RevisionConflict, match="provider setting revision changed"):
        settings.save_transaction(providers=(mutation,))


def test_chapter_proofreading_rounds_reload_and_resolve_their_cards(content_platform) -> None:
    _root, engine, repository, _storage, _importer, book, chapter = content_platform
    settings = SettingsRepository(engine)
    chapter_id = str(chapter["id"])
    defaults = default_translation_settings()["hqTranslation"]
    rounds = []
    for index in (1, 2):
        card = add_model_card(
            settings, "openai", f"vision-{index}", "vision", api_key=f"round-{index}-secret",
        )
        rounds.append({
            **defaults, "id": str(uuid.uuid4()), "name": f"Round {index}", "provider": card, "batchSize": index,
        })
    saved = repository.update_chapter_settings_memory(
        chapter_id=chapter_id, base_revision=1, payload={"proofreading": {"enabled": True, "rounds": rounds}},
    )["payload"]
    for round_config in saved["proofreading"]["rounds"]:
        assert "modelName" not in round_config and "customBaseUrl" not in round_config

    reopened = repository.translation_bootstrap(book_id=str(book["id"]), chapter_id=chapter_id)
    assert reopened["chapter"]["settingsMemory"] == saved
    resolved = SettingsResolver(engine).resolve_translation(
        chapter_id=chapter_id, command={"mode": "proofread", "executionMode": "sequential", "skipCompleted": False},
    )["proofreadingRounds"]
    assert [(row["model_name"], row["batchSize"], row["roundIndex"]) for row in resolved] == [
        ("vision-1", 1, 0), ("vision-2", 2, 1),
    ]
    assert [settings.resolve_secret(row["credentialVersionId"]) for row in resolved] == [
        {"api_key": "round-1-secret"}, {"api_key": "round-2-secret"},
    ]


def test_old_chapter_concurrency_is_bounded_on_load_and_save(content_platform) -> None:
    _root, engine, repository, _storage, _importer, book, chapter = content_platform
    chapter_id = str(chapter["id"])
    memory = {"parallel": {"enabled": True, "deepLearningLockSize": 8}, "targetLanguage": "zh"}
    with engine.begin() as connection:
        connection.execute(update(chapters).where(chapters.c.id == chapter_id).values(settings_memory_json=json.dumps(memory)))
    bootstrap = repository.translation_bootstrap(book_id=str(book["id"]), chapter_id=chapter_id)
    loaded = bootstrap["chapter"]["settingsMemory"]
    assert loaded == {"parallel": {"enabled": True, "deepLearningLockSize": 4}, "targetLanguage": "zh"}
    repository.update_chapter_settings_memory(chapter_id=chapter_id, base_revision=1, payload=memory)
    with engine.connect() as connection:
        saved = json.loads(connection.execute(select(chapters.c.settings_memory_json).where(chapters.c.id == chapter_id)).scalar_one())
    assert saved == loaded


def test_chapter_settings_memory_has_no_aggregate_byte_gate(content_platform) -> None:
    _root, _engine, repository, _storage, _importer, _book, chapter = (
        content_platform
    )
    prompt = "示" * 100_000
    payload = {
        "translatePrompt": prompt,
        "textboxPrompt": prompt,
    }

    updated = repository.update_chapter_settings_memory(
        chapter_id=str(chapter["id"]),
        base_revision=1,
        payload=payload,
    )

    assert updated["payload"] == payload
def test_page_import_publishes_source_and_webp_thumbnail_without_base64(
    content_platform,
) -> None:
    data_root, engine, repository, storage, importer, _book, chapter = content_platform
    result, replayed = _import(
        repository,
        importer,
        chapter_id=str(chapter["id"]),
        payload=_image_bytes((1200, 800)),
        logical_path="folder/page 1.png",
        key="page-1",
    )
    assert not replayed
    page = result["page"]
    assert page["width"] == 1200 and page["height"] == 800
    assert page["sourceUrl"].startswith("/api/v2/assets/")
    assert page["thumbnailSourceUrl"].startswith("/api/v2/assets/")
    assert "base64" not in str(result).lower()

    with engine.connect() as connection:
        asset_rows = list(
            connection.execute(
                select(
                    page_assets.c.role,
                    assets.c.relative_path,
                    assets.c.width,
                    assets.c.height,
                    assets.c.mime_type,
                )
                .join(assets, assets.c.id == page_assets.c.asset_id)
                .where(page_assets.c.page_id == page["id"])
                .order_by(page_assets.c.role)
            )
        )
    assert {row.role for row in asset_rows} == {"source", "thumbnail_source"}
    thumbnail = next(row for row in asset_rows if row.role == "thumbnail_source")
    assert thumbnail.mime_type == "image/webp"
    assert (thumbnail.width, thumbnail.height) == (320, 213)
    with Image.open(storage.resolve_relative_path(thumbnail.relative_path)) as decoded:
        assert decoded.format == "WEBP"
        assert decoded.size == (320, 213)


def test_page_import_api_materializes_the_submitted_style_and_replays(
    content_platform,
) -> None:
    data_root, engine, repository, _storage, _importer, _book, chapter = content_platform
    app = create_api_app(
        ApiSettings(
            data_root=data_root,
            identity=RuntimeIdentity(
                epoch_id="test-api",
                epoch_token="test-only",
                test_mode=True,
            ),
            engine=engine,
        )
    )
    client = app.test_client()
    chapter_id = str(chapter["id"])
    payload = _image_bytes((48, 72))
    text_style = {
        **DEFAULT_TEXT_STYLE,
        "fontSize": 37,
    }

    first = client.post(
        f"/api/v2/chapters/{chapter_id}/pages",
        data={
            "file": (BytesIO(payload), "api.png"),
            "logicalPath": "api.png",
            "textStyle": json.dumps(text_style),
        },
        headers={"Idempotency-Key": "api-page-stable-key"},
    )
    replay = client.post(
        f"/api/v2/chapters/{chapter_id}/pages",
        data={
            "file": (BytesIO(payload), "api.png"),
            "logicalPath": "api.png",
            "textStyle": json.dumps(text_style),
        },
        headers={"Idempotency-Key": "api-page-stable-key"},
    )

    assert first.status_code == 201
    assert replay.status_code == 200
    assert replay.headers["Idempotency-Replayed"] == "true"
    assert replay.get_json() == first.get_json()
    assert len(repository.list_pages(chapter_id=chapter_id, all_pages=True)["items"]) == 1
    page_id = first.get_json()["page"]["id"]
    document = client.get(f"/api/v2/pages/{page_id}/document").get_json()
    assert document["defaultFontId"] == text_style["fontFamily"]
    assert document["pageStyleDefaults"] == {
        key: value for key, value in text_style.items() if key != "fontFamily"
    }


def test_page_import_api_requires_a_complete_text_style(content_platform) -> None:
    data_root, engine, repository, _storage, _importer, _book, chapter = content_platform
    app = create_api_app(
        ApiSettings(
            data_root=data_root,
            identity=RuntimeIdentity(
                epoch_id="test-page-style-api",
                epoch_token="test-only",
                test_mode=True,
            ),
            engine=engine,
        )
    )
    response = app.test_client().post(
        f"/api/v2/chapters/{chapter['id']}/pages",
        data={
            "file": (BytesIO(_image_bytes((48, 72))), "api.png"),
            "logicalPath": "api.png",
        },
        headers={"Idempotency-Key": "api-page-missing-style"},
    )

    assert response.status_code == 422
    assert response.get_json()["error"]["message"] == (
        "multipart field 'textStyle' must be a JSON object"
    )
    assert repository.list_pages(
        chapter_id=str(chapter["id"]),
        all_pages=True,
    )["items"] == []


def test_page_import_materializes_the_submitted_font_as_a_foreign_key(
    content_platform,
) -> None:
    _root, engine, repository, _storage, importer, _book, chapter = content_platform
    font_id = "10000000-0000-0000-0000-000000000001"
    with engine.begin() as connection:
        connection.execute(
            insert(fonts).values(
                id=font_id,
                display_name="测试字体",
                owner_user_id=None,
                relative_path="fonts/shared/test-font.ttf",
            )
        )
        style = json.loads(
            connection.execute(
                select(app_settings.c.payload_json).where(
                    app_settings.c.domain == "text_style_defaults"
                )
            ).scalar_one()
        )
        style["fontFamily"] = font_id
        style["layoutDirection"] = "horizontal"
        style["inpaintMethod"] = "litelama"

    result, _replayed = _import(
        repository,
        importer,
        chapter_id=str(chapter["id"]),
        payload=_image_bytes((64, 96)),
        logical_path="font-default.png",
        key="font-default-import",
        text_style=style,
    )
    page_id = str(result["page"]["id"])

    with engine.connect() as connection:
        stored = connection.execute(
            select(
                pages.c.default_font_id,
                pages.c.page_style_defaults_json,
            ).where(pages.c.id == page_id)
        ).mappings().one()
    page_style = json.loads(stored["page_style_defaults_json"])
    assert stored["default_font_id"] == font_id
    assert "fontFamily" not in page_style
    assert page_style["layoutDirection"] == "horizontal"
    assert page_style["inpaintMethod"] == "litelama"


@pytest.mark.parametrize(
    ("patch", "message"),
    [
        ({"fontSize": 0}, "fontSize"),
        ({"textColor": "black"}, "textColor"),
        ({"layoutDirection": "diagonal"}, "layoutDirection"),
        ({"lineSpacing": float("inf")}, "lineSpacing"),
        ({"strokeWidth": -0.1}, "strokeWidth"),
        ({"strokeWidth": float("inf")}, "strokeWidth"),
        ({"strokeWidth": True}, "strokeWidth"),
        ({"strokeWidth": "1.2"}, "strokeWidth"),
        ({"inpaintMethod": "auto"}, "inpaintMethod"),
        ({"fontFamily": DEFAULT_FONT_ID}, "unknown page style fields"),
    ],
)
def test_page_style_patch_is_validated_by_the_backend_domain(
    content_platform,
    patch,
    message,
) -> None:
    _root, _engine, repository, _storage, importer, _book, chapter = content_platform
    result, _replayed = _import(
        repository,
        importer,
        chapter_id=str(chapter["id"]),
        payload=_image_bytes((64, 96)),
        logical_path="style-validation.png",
        key=f"style-validation-{message}",
    )

    with pytest.raises(ValueError, match=message):
        repository.mutate_page_document(
            page_id=str(result["page"]["id"]),
            base_revision=1,
            mutations=[],
            idempotency_key=f"style-validation-document-{message}",
            page_style_defaults_patch=patch,
        )


def test_long_strip_thumbnail_uses_width_cap_and_top_crop(content_platform) -> None:
    _root, engine, repository, _storage, importer, _book, chapter = content_platform
    result, _ = _import(
        repository,
        importer,
        chapter_id=str(chapter["id"]),
        payload=_image_bytes((500, 5000)),
        logical_path="webtoon.png",
        key="webtoon",
    )
    with engine.connect() as connection:
        thumbnail_id = connection.execute(
            select(page_assets.c.asset_id).where(
                page_assets.c.page_id == result["page"]["id"],
                page_assets.c.role == "thumbnail_source",
            )
        ).scalar_one()
        dimensions = connection.execute(
            select(assets.c.width, assets.c.height).where(assets.c.id == thumbnail_id)
        ).one()
    assert dimensions == (320, 1280)


def test_import_is_idempotent_and_duplicate_names_are_server_deduplicated(
    content_platform,
) -> None:
    _root, engine, repository, _storage, importer, _book, chapter = content_platform
    chapter_id = str(chapter["id"])
    payload = _image_bytes((30, 40))
    first, _ = _import(
        repository,
        importer,
        chapter_id=chapter_id,
        payload=payload,
        logical_path="page.png",
        key="same",
    )
    replay, replayed = importer.import_page(
        chapter_id=chapter_id,
        logical_path="page.png",
        text_style=dict(DEFAULT_TEXT_STYLE),
        upload=BytesIO(payload),
        idempotency_key="same",
    )
    assert replayed and replay == first
    changed_style = dict(DEFAULT_TEXT_STYLE)
    changed_style["fontSize"] = int(changed_style["fontSize"]) + 1
    with pytest.raises(IdempotencyConflict):
        importer.import_page(
            chapter_id=chapter_id,
            logical_path="page.png",
            text_style=changed_style,
            upload=BytesIO(payload),
            idempotency_key="same",
        )
    with pytest.raises(IdempotencyConflict):
        importer.import_page(
            chapter_id=chapter_id,
            logical_path="page.png",
            text_style=dict(DEFAULT_TEXT_STYLE),
            upload=BytesIO(_image_bytes((31, 40))),
            idempotency_key="same",
        )

    second, _ = _import(
        repository,
        importer,
        chapter_id=chapter_id,
        payload=payload,
        logical_path="page.png",
        key="different",
    )
    assert second["page"]["logicalSourcePath"] == "page (2).png"
    with engine.connect() as connection:
        assert connection.execute(
            select(pages.c.id).where(pages.c.chapter_id == chapter_id)
        ).all().__len__() == 2


@pytest.mark.parametrize(
    "initial_names,deleted_name,failed_name,added_names,expected_names",
    [
        (["10.png", "2.png", "1.png"], None, None, [], ["1.png", "2.png", "10.png"]),
        (
            ["001.png", "003.png", "010.png"], None, None, ["002.png"],
            ["001.png", "002.png", "003.png", "010.png"],
        ),
        (
            ["001.png", "002.png", "003.png"], "002.png", None, ["002.png"],
            ["001.png", "002.png", "003.png"],
        ),
        (
            ["001.png", "003.png"], None, "002.png", ["010.png", "002.png"],
            ["001.png", "002.png", "003.png", "010.png"],
        ),
    ],
    ids=["initial-import", "append", "delete-reimport", "retry-failed"],
)
def test_image_import_keeps_persisted_natural_page_order(
    content_platform, initial_names, deleted_name, failed_name, added_names, expected_names,
) -> None:
    root, engine, repository, _storage, _importer, book, chapter = content_platform
    chapter_id = str(chapter["id"])
    app = create_api_app(ApiSettings(
        data_root=root, engine=engine,
        identity=RuntimeIdentity(epoch_id="test-order", epoch_token="test-only", test_mode=True),
    ))
    client = app.test_client()
    endpoint = f"/api/v2/chapters/{chapter_id}/pages"
    keys = {}

    def upload(name, *, valid=True):
        response = client.post(
            endpoint,
            data={
                "file": (BytesIO(_image_bytes((30, 40)) if valid else b"invalid"), name),
                "logicalPath": name,
                "textStyle": json.dumps(DEFAULT_TEXT_STYLE),
            },
            headers={"Idempotency-Key": keys.setdefault(name, str(uuid.uuid4()))},
        )
        if valid:
            assert response.status_code == 201
            page = response.get_json()["page"]
            assert client.get(f"/api/v2/pages/{page['id']}").get_json()["ordinal"] == page["ordinal"]
        else:
            assert response.status_code == 422
        return response

    imported = {name: upload(name).get_json()["page"]["id"] for name in initial_names}
    if deleted_name:
        response = client.delete(f"/api/v2/pages/{imported.pop(deleted_name)}")
        assert response.status_code == 200
        keys.pop(deleted_name)
    retained = {page_id: repository.get_page_document(page_id) for page_id in imported.values()}
    before_revision = client.get(endpoint).get_json()["pageOrderRevision"]
    if failed_name:
        upload(failed_name, valid=False)
        assert client.get(endpoint).get_json()["pageOrderRevision"] == before_revision
    for name in added_names:
        upload(name)

    current = client.get(endpoint, query_string={"all": "1"}).get_json()
    assert [page["logicalSourcePath"] for page in current["items"]] == expected_names
    assert [page["ordinal"] for page in current["items"]] == list(range(1, len(expected_names) + 1))
    assert current["pageOrderRevision"] == before_revision + len(added_names)
    assert {page_id: repository.get_page_document(page_id) for page_id in imported.values()} == retained

    # A replay must neither append another page nor alter the already saved order.
    last_name = (added_names or initial_names)[-1]
    replay = client.post(
        endpoint,
        data={
            "file": (BytesIO(_image_bytes((30, 40))), last_name),
            "logicalPath": last_name,
            "textStyle": json.dumps(DEFAULT_TEXT_STYLE),
        },
        headers={"Idempotency-Key": keys[last_name]},
    )
    assert replay.status_code == 200
    assert client.get(endpoint, query_string={"all": "1"}).get_json() == current
    bootstrap = client.get(
        "/api/v2/translation/bootstrap",
        query_string={"bookId": book["id"], "chapterId": chapter_id},
    ).get_json()
    assert bootstrap["pages"] == current

    reopened = create_sqlite_engine(root / "saber.sqlite3")
    try:
        assert ContentRepository(reopened).list_pages(chapter_id=chapter_id, all_pages=True) == current
    finally:
        reopened.dispose()


@pytest.mark.parametrize("last_ordinal", [3, 8, 10_000])
def test_image_import_sorts_existing_pages_with_ordinal_gaps(content_platform, last_ordinal) -> None:
    _root, engine, repository, _storage, importer, _book, chapter = content_platform
    chapter_id = str(chapter["id"])
    for name in ("001.png", "010.png"):
        imported, _ = _import(
            repository, importer, chapter_id=chapter_id,
            payload=_image_bytes((30, 40)), logical_path=name, key=name,
        )
    with engine.begin() as connection:
        connection.execute(update(pages).where(pages.c.id == imported["page"]["id"]).values(ordinal=last_ordinal))
    imported, _ = _import(
        repository, importer, chapter_id=chapter_id,
        payload=_image_bytes((30, 40)), logical_path="002.png", key="002.png",
    )
    assert imported["page"]["ordinal"] == 2
    current = repository.list_pages(chapter_id=chapter_id, all_pages=True)
    assert [(page["ordinal"], page["logicalSourcePath"]) for page in current["items"]] == [
        (1, "001.png"), (2, "002.png"), (3, "010.png"),
    ]


def test_page_listing_is_cursor_paginated_metadata_only(content_platform) -> None:
    _root, _engine, repository, _storage, importer, _book, chapter = content_platform
    chapter_id = str(chapter["id"])
    for index in range(3):
        _import(
            repository,
            importer,
            chapter_id=chapter_id,
            payload=_image_bytes((10 + index, 20)),
            logical_path=f"{index}.png",
            key=f"key-{index}",
        )
    first = repository.list_pages(chapter_id=chapter_id, limit=2)
    second = repository.list_pages(
        chapter_id=chapter_id,
        after_ordinal=int(first["nextCursor"]),
        limit=2,
    )
    assert [item["ordinal"] for item in first["items"]] == [1, 2]
    assert [item["ordinal"] for item in second["items"]] == [3]
    assert "base64" not in str(first).lower()

    page_id = str(first["items"][0]["id"])
    summary = repository.get_page_summary(page_id)
    assert summary == first["items"][0]
    assert summary["sourceUrl"].startswith("/api/v2/assets/")


def test_clear_chapter_pages_is_one_guarded_atomic_backend_command(
    content_platform,
) -> None:
    root, engine, repository, _storage, importer, book, chapter = content_platform
    chapter_id = str(chapter["id"])
    for index in range(2):
        _import(
            repository,
            importer,
            chapter_id=chapter_id,
            payload=_image_bytes((16 + index, 24)),
            logical_path=f"clear-{index}.png",
            key=f"clear-{index}",
        )
    with engine.connect() as connection:
        revision_before = connection.execute(
            select(chapters.c.page_order_revision).where(
                chapters.c.id == chapter_id
            )
        ).scalar_one()
    with engine.begin() as connection:
        connection.execute(
            insert(jobs).values(
                id="clear-pages-blocker",
                kind="translation",
                status="queued",
                book_id=str(book["id"]),
                chapter_id=chapter_id,
                config_json="{}",
                latest_progress_json=_stored_job_progress(),
            )
        )

    app = create_api_app(
        ApiSettings(
            data_root=root,
            identity=RuntimeIdentity(
                epoch_id="test-clear-pages-api",
                epoch_token="test-only",
                test_mode=True,
            ),
            engine=engine,
        )
    )
    client = app.test_client()
    blocked = client.delete(
        f"/api/v2/chapters/{chapter_id}/pages",
        headers={"Idempotency-Key": "clear-pages-blocked"},
    )
    assert blocked.status_code == 423
    assert blocked.get_json()["error"] == {
        "code": "chapter_locked",
        "message": "content is still referenced by active work",
        "details": {
            "jobs": [
                {
                    "jobId": "clear-pages-blocker",
                    "status": "queued",
                }
            ],
            "operationIds": [],
        },
    }
    assert len(repository.list_pages(chapter_id=chapter_id, all_pages=True)["items"]) == 2

    with engine.begin() as connection:
        connection.execute(
            jobs.delete().where(jobs.c.id == "clear-pages-blocker")
        )
    cleared = client.delete(
        f"/api/v2/chapters/{chapter_id}/pages",
        headers={"Idempotency-Key": "clear-pages-success"},
    )
    assert cleared.status_code == 200
    assert cleared.get_json() == {"deletedCount": 2}
    assert repository.list_pages(chapter_id=chapter_id, all_pages=True)["items"] == []
    with engine.connect() as connection:
        revision_after = connection.execute(
            select(chapters.c.page_order_revision).where(
                chapters.c.id == chapter_id
            )
        ).scalar_one()
    assert revision_after == revision_before + 1


def test_single_page_summary_route_returns_only_requested_page(content_platform) -> None:
    root, engine, repository, _storage, importer, _book, chapter = content_platform
    imported, _replayed = _import(
        repository,
        importer,
        chapter_id=str(chapter["id"]),
        payload=_image_bytes((14, 21)),
        logical_path="single.png",
        key="single-summary",
    )
    app = create_api_app(
        ApiSettings(
            data_root=root,
            identity=RuntimeIdentity(
                epoch_id="test-page-summary-api",
                epoch_token="test-only",
                test_mode=True,
            ),
            engine=engine,
        )
    )
    response = app.test_client().get(f"/api/v2/pages/{imported['page']['id']}")
    assert response.status_code == 200
    summary = response.get_json()
    assert summary["id"] == imported["page"]["id"]
    assert summary["sourceUrl"] == imported["page"]["sourceUrl"]
    assert summary["thumbnailSourceUrl"] == imported["page"]["thumbnailSourceUrl"]
    assert summary["renderStatus"] == "not_rendered"
    assert "base64" not in response.get_data(as_text=True).lower()


def test_last_visited_page_is_independent_last_write_wins(
    content_platform,
) -> None:
    _root, _engine, repository, _storage, importer, book, chapter = (
        content_platform
    )
    first, _replayed = _import(
        repository,
        importer,
        chapter_id=str(chapter["id"]),
        payload=_image_bytes((120, 180)),
        logical_path="001.png",
        key="navigation-first",
    )
    second, _replayed = _import(
        repository,
        importer,
        chapter_id=str(chapter["id"]),
        payload=_image_bytes((120, 180), color=(60, 40, 20)),
        logical_path="002.png",
        key="navigation-second",
    )

    initial = repository.update_last_visited_page(
        chapter_id=str(chapter["id"]),
        page_id=str(first["page"]["id"]),
    )
    stale_tab = repository.update_last_visited_page(
        chapter_id=str(chapter["id"]),
        page_id=str(second["page"]["id"]),
    )
    bootstrap = repository.translation_bootstrap(
        book_id=str(book["id"]),
        chapter_id=str(chapter["id"]),
    )

    assert initial["revision"] == 1
    assert stale_tab["revision"] == 2
    assert bootstrap["navigation"] == {
        "lastVisitedPageId": str(second["page"]["id"]),
        "revision": 2,
    }


def test_deleting_recreated_chapters_after_reordering_keeps_contiguous_ordinals(
    content_platform,
) -> None:
    _root, _engine, repository, _storage, _importer, book, first = content_platform
    book_id = str(book["id"])
    removed = repository.create_chapter(book_id=book_id, title="Removed")
    last = repository.create_chapter(book_id=book_id, title="Last")
    repository.delete_chapter(str(removed["id"]))
    replacement = repository.create_chapter(book_id=book_id, title="Replacement")
    order = [str(first["id"]), str(replacement["id"]), str(last["id"])]
    revision = repository.list_chapters(book_id)["book"]["chapter_order_revision"]
    revision = repository.reorder_chapters(
        book_id=book_id, ordered_ids=order, base_revision=revision,
    )
    for chapter_id in order:
        repository.delete_chapter(chapter_id)
        revision += 1
        order = [value for value in order if value != chapter_id]
        current = repository.list_chapters(book_id)
        assert [(row["id"], row["ordinal"]) for row in current["chapters"]] == [
            (value, index) for index, value in enumerate(order, start=1)
        ]
        assert current["book"]["chapter_order_revision"] == revision


@pytest.mark.parametrize("deleted_index", [0, 1, 2, 3])
def test_deleting_reordered_pages_keeps_remaining_content_and_ordinals(
    content_platform, deleted_index,
) -> None:
    _root, _engine, repository, _storage, importer, _book, chapter = content_platform
    chapter_id = str(chapter["id"])
    ids = []
    for index in range(4):
        imported, _ = _import(
            repository, importer, chapter_id=chapter_id,
            payload=_image_bytes((20, 30), color=(index, 20, 30)),
            logical_path=f"{index}.png", key=f"page-delete-{index}",
        )
        ids.append(str(imported["page"]["id"]))
    order = ids[::-1]
    revision = repository.list_pages(chapter_id=chapter_id, all_pages=True)["pageOrderRevision"]
    revision = repository.reorder_pages(
        chapter_id=chapter_id, ordered_ids=order, base_revision=revision,
    )
    remaining = [value for index, value in enumerate(order) if index != deleted_index]
    documents = {value: repository.get_page_document(value) for value in remaining}
    repository.delete_page(order[deleted_index])
    current = repository.list_pages(chapter_id=chapter_id, all_pages=True)
    assert [(row["id"], row["ordinal"]) for row in current["items"]] == [
        (value, index) for index, value in enumerate(remaining, start=1)
    ]
    assert current["pageOrderRevision"] == revision + 1
    assert {value: repository.get_page_document(value) for value in remaining} == documents
    for page_id in remaining:
        repository.delete_page(page_id)
    assert repository.list_pages(chapter_id=chapter_id, all_pages=True)["items"] == []


def test_page_import_and_chapter_order_cas_enforce_backend_ownership(
    content_platform,
) -> None:
    _root, engine, repository, _storage, importer, book, chapter = content_platform
    chapter_id = str(chapter["id"])
    second = repository.create_chapter(book_id=str(book["id"]), title="Second")
    revision = repository.list_chapters(str(book["id"]))["book"][
        "chapter_order_revision"
    ]
    updated = repository.reorder_chapters(
        book_id=str(book["id"]),
        ordered_ids=[str(second["id"]), chapter_id],
        base_revision=int(revision),
    )
    assert updated == int(revision) + 1
    with pytest.raises(ContentConflict):
        repository.reorder_chapters(
            book_id=str(book["id"]),
            ordered_ids=[chapter_id, str(second["id"])],
            base_revision=int(revision),
        )

    with engine.begin() as connection:
        connection.execute(
            insert(jobs).values(
                id="lock-job",
                kind="translation",
                status="queued",
                chapter_id=chapter_id,
                config_json="{}",
                latest_progress_json=_stored_job_progress(),
            )
        )
        connection.execute(
            insert(chapter_write_locks).values(
                chapter_id=chapter_id,
                job_id="lock-job",
            )
        )
    with pytest.raises(ContentLocked):
        importer.import_page(
            chapter_id=chapter_id,
            logical_path="blocked.png",
            text_style=dict(DEFAULT_TEXT_STYLE),
            upload=BytesIO(_image_bytes((20, 20))),
            idempotency_key="blocked-page",
        )


def test_media_api_streams_immutable_asset_and_honors_conditional_get(
    content_platform,
) -> None:
    data_root, engine, repository, _storage, importer, _book, chapter = content_platform
    result, _ = _import(
        repository,
        importer,
        chapter_id=str(chapter["id"]),
        payload=_image_bytes((20, 20)),
        logical_path="media.png",
        key="media",
    )
    app = create_api_app(
        ApiSettings(
            data_root=data_root,
            identity=RuntimeIdentity(
                epoch_id="test-api",
                epoch_token="test-only",
                test_mode=True,
            ),
            engine=engine,
        )
    )
    client = app.test_client()
    first = client.get(result["page"]["thumbnailSourceUrl"])
    assert first.status_code == 200
    assert first.content_type == "image/webp"
    assert "immutable" in first.headers["Cache-Control"]
    assert first.headers["ETag"]
    conditional = client.get(
        result["page"]["thumbnailSourceUrl"],
        headers={"If-None-Match": first.headers["ETag"]},
    )
    assert conditional.status_code == 304
    download = client.get(
        f'{result["page"]["thumbnailSourceUrl"]}?download=1'
        "&filename=original_media.png",
    )
    assert download.status_code == 200
    assert "original_media.png" in download.headers["Content-Disposition"]
    assert "original_media.png.webp" not in download.headers["Content-Disposition"]
    extensionless_download = client.get(
        f'{result["page"]["thumbnailSourceUrl"]}?download=1'
        "&filename=task-artifact",
    )
    assert extensionless_download.status_code == 200
    assert (
        "task-artifact.webp"
        in extensionless_download.headers["Content-Disposition"]
    )

    for fmt, suffix, mime in (("jpeg", "jpg", "image/jpeg"), ("png", "png", "image/png")):
        with client.get(f'{result["page"]["sourceUrl"]}?download=1&filename=page.wrong&imageFormat={fmt}') as encoded:
            assert encoded.status_code == 200
            assert encoded.content_type == mime
            assert f"page.{suffix}" in encoded.headers["Content-Disposition"]
            assert encoded.headers["Cache-Control"] == "no-store"
            with Image.open(BytesIO(encoded.data)) as image:
                assert image.size == (20, 20)
                assert image.format == ("JPEG" if fmt == "jpeg" else "PNG")
    assert client.get(f'{result["page"]["sourceUrl"]}?download=1&imageFormat=gif').status_code == 422
    assert client.get(f'{result["page"]["sourceUrl"]}?imageFormat=png').status_code == 422


def test_media_api_marks_missing_object_as_failed_integrity(
    content_platform,
) -> None:
    data_root, engine, repository, storage, importer, _book, chapter = content_platform
    result, _ = _import(
        repository,
        importer,
        chapter_id=str(chapter["id"]),
        payload=_image_bytes((20, 20)),
        logical_path="missing.png",
        key="missing-media",
    )
    asset_id = result["page"]["thumbnailSourceUrl"].rsplit("/", 1)[-1]
    record = storage.get_record(asset_id)
    assert record is not None
    storage.resolve_relative_path(record.relative_path).unlink()

    app = create_api_app(
        ApiSettings(
            data_root=data_root,
            identity=RuntimeIdentity(
                epoch_id="test-api",
                epoch_token="test-only",
                test_mode=True,
            ),
            engine=engine,
        )
    )
    response = app.test_client().get(result["page"]["thumbnailSourceUrl"])

    assert response.status_code == 404
    assert response.get_json()["error"]["code"] == "asset_missing"
    with engine.connect() as connection:
        status = connection.execute(
            select(assets.c.integrity_status).where(assets.c.id == asset_id)
        ).scalar_one()
    assert status == "missing"


def test_page_document_uses_stable_bubble_ids_and_revision_cas(
    content_platform,
) -> None:
    _root, _engine, repository, _storage, importer, _book, chapter = content_platform
    imported, _ = _import(
        repository,
        importer,
        chapter_id=str(chapter["id"]),
        payload=_image_bytes((50, 50)),
        logical_path="document.png",
        key="document",
    )
    page_id = str(imported["page"]["id"])
    created, _ = repository.mutate_page_document(
        page_id=page_id,
        base_revision=1,
        mutations=[
            {
                "op": "create",
                "clientMutationId": "document-create-bubble",
                "fields": _bubble_fields(
                    translatedText="hello",
                    fontSize=24,
                ),
            }
        ],
        idempotency_key="document-create",
    )
    created_document = created["document"]
    bubble_id = created["mutationResults"][0]["bubbleId"]
    assert str(uuid.UUID(bubble_id)) == bubble_id
    assert created_document["documentRevision"] == 2
    assert created_document["renderStatus"] == "stale"
    assert created_document["bubbles"][0]["bubbleId"] == bubble_id
    with pytest.raises(ValueError, match="cannot provide bubbleId"):
        repository.mutate_page_document(
            page_id=page_id,
            base_revision=2,
            mutations=[
                {
                    "op": "create",
                    "clientMutationId": "client-cannot-assign-fact-id",
                    "bubbleId": "00000000-0000-0000-0000-000000000111",
                    "fields": {},
                }
            ],
            idempotency_key="document-client-fact-id",
        )
    with pytest.raises(ValueError, match="non-payload"):
        repository.mutate_page_document(
            page_id=page_id,
            base_revision=2,
            mutations=[
                {
                    "op": "create",
                    "clientMutationId": "document-payload-font-path",
                    "fields": {"fontFamily": "fonts/client-path.ttf"},
                }
            ],
            idempotency_key="document-payload-font-path",
        )
    patched, _ = repository.mutate_page_document(
        page_id=page_id,
        base_revision=2,
        mutations=[
            {
                "op": "patch",
                "clientMutationId": "document-patch-bubble",
                "bubbleId": bubble_id,
                "fields": {"translatedText": "translated"},
            }
        ],
        idempotency_key="document-patch",
    )
    assert (
        patched["document"]["bubbles"][0]["payload"]["translatedText"]
        == "translated"
    )
    with pytest.raises(ContentConflict):
        repository.mutate_page_document(
            page_id=page_id,
            base_revision=2,
            mutations=[
                {
                    "op": "delete",
                    "clientMutationId": "document-delete-bubble",
                    "bubbleId": bubble_id,
                }
            ],
            idempotency_key="document-stale-delete",
        )


def test_bubble_mutations_mark_detection_processed_but_style_changes_do_not(
    content_platform,
) -> None:
    (
        _root,
        engine,
        repository,
        _storage,
        importer,
        _book,
        chapter,
    ) = content_platform
    imported, _ = _import(
        repository,
        importer,
        chapter_id=str(chapter["id"]),
        payload=_image_bytes((80, 80)),
        logical_path="detection-state.png",
        key="detection-state",
    )
    page_id = str(imported["page"]["id"])

    def detection_state() -> str:
        with engine.connect() as connection:
            return str(
                connection.execute(
                    select(pages.c.detection_state).where(pages.c.id == page_id)
                ).scalar_one()
            )

    def reset_detection_state() -> None:
        with engine.begin() as connection:
            connection.execute(
                update(pages)
                .where(pages.c.id == page_id)
                .values(detection_state="unprocessed")
            )

    styled, _ = repository.mutate_page_document(
        page_id=page_id,
        base_revision=1,
        mutations=[],
        idempotency_key="detection-state-style",
        page_style_defaults_patch={"fontSize": 31},
    )
    assert detection_state() == "unprocessed"

    created, _ = repository.mutate_page_document(
        page_id=page_id,
        base_revision=styled["document"]["documentRevision"],
        mutations=[
            {
                "op": "create",
                "clientMutationId": "detection-state-create",
                "fields": _bubble_fields(coords=[4, 5, 44, 52]),
            }
        ],
        idempotency_key="detection-state-create",
    )
    bubble_id = created["mutationResults"][0]["bubbleId"]
    assert detection_state() == "processed"

    reset_detection_state()
    patched, _ = repository.mutate_page_document(
        page_id=page_id,
        base_revision=created["document"]["documentRevision"],
        mutations=[
            {
                "op": "patch",
                "clientMutationId": "detection-state-patch",
                "bubbleId": bubble_id,
                "fields": {"rotationAngle": 17},
            }
        ],
        idempotency_key="detection-state-patch",
    )
    assert detection_state() == "processed"

    reset_detection_state()
    reset, _ = repository.mutate_page_document(
        page_id=page_id,
        base_revision=patched["document"]["documentRevision"],
        mutations=[
            {
                "op": "reset",
                "clientMutationId": "detection-state-reset",
                "bubbleId": bubble_id,
                "fields": _bubble_fields(coords=[6, 7, 48, 56]),
            }
        ],
        idempotency_key="detection-state-reset",
    )
    assert detection_state() == "processed"

    reset_detection_state()
    deleted, _ = repository.mutate_page_document(
        page_id=page_id,
        base_revision=reset["document"]["documentRevision"],
        mutations=[
            {
                "op": "delete",
                "clientMutationId": "detection-state-delete",
                "bubbleId": bubble_id,
            }
        ],
        idempotency_key="detection-state-delete",
    )
    assert deleted["document"]["bubbles"] == []
    assert detection_state() == "processed"


def test_page_document_derives_auto_direction_from_geometry_without_overwriting_actual_direction(
    content_platform,
) -> None:
    _root, _engine, repository, _storage, importer, _book, chapter = content_platform
    imported, _ = _import(
        repository,
        importer,
        chapter_id=str(chapter["id"]),
        payload=_image_bytes((200, 200)),
        logical_path="auto-direction.png",
        key="auto-direction-page",
    )
    page_id = str(imported["page"]["id"])
    created, _ = repository.mutate_page_document(
        page_id=page_id,
        base_revision=1,
        mutations=[{
            "op": "create",
            "clientMutationId": "auto-direction-create",
            "fields": _bubble_fields(
                coords=[0, 0, 80, 160],
                textDirection="vertical",
            ),
        }],
        idempotency_key="auto-direction-create-command",
    )
    bubble = created["document"]["bubbles"][0]
    assert bubble["payload"]["autoTextDirection"] == "vertical"

    updated, _ = repository.mutate_page_document(
        page_id=page_id,
        base_revision=2,
        mutations=[{
            "op": "patch",
            "clientMutationId": "auto-direction-resize",
            "bubbleId": bubble["bubbleId"],
            "fields": {"coords": [0, 0, 160, 80]},
        }],
        idempotency_key="auto-direction-resize-command",
    )
    resized = updated["document"]["bubbles"][0]["payload"]
    assert resized["autoTextDirection"] == "horizontal"
    assert resized["textDirection"] == "vertical"

    with pytest.raises(ValueError, match="unknown bubble fields: autoTextDirection"):
        repository.mutate_page_document(
            page_id=page_id,
            base_revision=3,
            mutations=[{
                "op": "patch",
                "clientMutationId": "client-auto-direction",
                "bubbleId": bubble["bubbleId"],
                "fields": {"autoTextDirection": "vertical"},
            }],
            idempotency_key="client-auto-direction-command",
        )


def test_page_document_mutation_has_no_bubble_count_gate(content_platform) -> None:
    _root, _engine, repository, _storage, importer, _book, chapter = content_platform
    imported, _ = _import(
        repository,
        importer,
        chapter_id=str(chapter["id"]),
        payload=_image_bytes((50, 50)),
        logical_path="many-bubbles.png",
        key="many-bubbles-page",
    )
    mutations = [
        {
            "op": "create",
            "clientMutationId": f"many-bubbles-{index}",
            "fields": _bubble_fields(translatedText=str(index)),
        }
        for index in range(501)
    ]

    result, _ = repository.mutate_page_document(
        page_id=str(imported["page"]["id"]),
        base_revision=1,
        mutations=mutations,
        idempotency_key="many-bubbles-mutation",
    )

    assert len(result["mutationResults"]) == 501
    assert len(result["document"]["bubbles"]) == 501


def test_page_document_allows_propagating_current_style_without_a_style_patch(
    content_platform,
) -> None:
    _root, _engine, repository, _storage, importer, _book, chapter = content_platform
    imported, _ = _import(
        repository,
        importer,
        chapter_id=str(chapter["id"]),
        payload=_image_bytes((50, 50)),
        logical_path="propagate-current-style.png",
        key="propagate-current-style-page",
    )
    created, _ = repository.mutate_page_document(
        page_id=str(imported["page"]["id"]),
        base_revision=1,
        mutations=[
            {
                "op": "create",
                "clientMutationId": "propagate-current-style-create",
                "fields": _bubble_fields(translatedText="text"),
            }
        ],
        idempotency_key="propagate-current-style-create-command",
    )

    result, _ = repository.mutate_page_document(
        page_id=str(imported["page"]["id"]),
        base_revision=created["document"]["documentRevision"],
        mutations=[],
        propagate_style_fields=["inlineAlign", "blockAlign"],
        idempotency_key="propagate-current-style-command",
    )

    payload = result["document"]["bubbles"][0]["payload"]
    assert payload["inlineAlign"] == "start"
    assert payload["blockAlign"] == "center-center"


def test_page_document_rejects_malformed_bubble_payload(
    content_platform,
) -> None:
    _root, engine, repository, _storage, importer, _book, chapter = content_platform
    imported, _ = _import(
        repository,
        importer,
        chapter_id=str(chapter["id"]),
        payload=_image_bytes((50, 50)),
        logical_path="bubble-schema.png",
        key="bubble-schema-page",
    )
    page_id = str(imported["page"]["id"])
    created, _ = repository.mutate_page_document(
        page_id=page_id,
        base_revision=1,
        mutations=[{
            "op": "create",
            "clientMutationId": "bubble-schema-create",
            "fields": _bubble_fields(),
        }],
        idempotency_key="bubble-schema-create-command",
    )
    bubble_id = created["mutationResults"][0]["bubbleId"]

    with engine.begin() as connection:
        connection.execute(
            update(bubbles)
            .where(bubbles.c.id == bubble_id)
            .values(payload_json="{}")
        )

    with pytest.raises(ValueError, match="bubble payload is missing fields"):
        repository.get_page_document(page_id)


def test_content_rejects_malformed_embedded_documents(
    content_platform,
) -> None:
    _root, engine, repository, _storage, importer, book, chapter = content_platform
    imported, _ = _import(
        repository,
        importer,
        chapter_id=str(chapter["id"]),
        payload=_image_bytes((50, 50)),
        logical_path="noncurrent-schema.png",
        key="noncurrent-schema-page",
    )
    page_id = str(imported["page"]["id"])

    with engine.begin() as connection:
        connection.execute(
            update(translation_constraints)
            .where(translation_constraints.c.book_id == book["id"])
            .values(payload_json="[]")
        )
        connection.execute(
            update(chapters)
            .where(chapters.c.id == chapter["id"])
            .values(settings_memory_json="[]")
        )
        connection.execute(
            update(pages)
            .where(pages.c.id == page_id)
            .values(page_style_defaults_json="[]")
        )

    with pytest.raises(ValueError, match="translation constraints must be an object"):
        repository.get_constraints(str(book["id"]))
    repository.update_constraints(
        book_id=str(book["id"]),
        base_revision=1,
        payload=empty_translation_constraints(),
    )
    repository.update_chapter_settings_memory(
        chapter_id=str(chapter["id"]),
        base_revision=1,
        payload={},
    )
    with pytest.raises(ValueError, match="page text style must be an object"):
        repository.get_page_document(page_id)


def test_page_document_route_persists_editor_mutations_and_optional_font(
    content_platform,
) -> None:
    data_root, engine, repository, _storage, importer, _book, chapter = (
        content_platform
    )
    imported, _ = _import(
        repository,
        importer,
        chapter_id=str(chapter["id"]),
        payload=_image_bytes((80, 120)),
        logical_path="editor-route.png",
        key="editor-route",
    )
    page_id = str(imported["page"]["id"])
    app = create_api_app(
        ApiSettings(
            data_root=data_root,
            identity=RuntimeIdentity(
                epoch_id="test-editor-route-api",
                epoch_token="test-only",
                test_mode=True,
            ),
            engine=engine,
        )
    )
    client = app.test_client()
    mutation_response = client.patch(
        f"/api/v2/pages/{page_id}/document",
        headers={"Idempotency-Key": "editor-route-mutation"},
        json={
            "baseRevision": 1,
            "mutations": [
                {
                    "op": "create",
                    "clientMutationId": "editor-route-create",
                    "fields": _bubble_fields(
                        translatedText="编辑写入",
                        coords=[5, 6, 50, 60],
                        fontSize=20,
                    ),
                }
            ],
        },
    )

    assert mutation_response.status_code == 200
    mutated = mutation_response.get_json()
    bubble_id = mutated["mutationResults"][0]["bubbleId"]
    assert mutated["document"]["documentRevision"] == 2
    assert mutated["document"]["bubbles"][0]["bubbleId"] == bubble_id
    assert (
        mutated["document"]["bubbles"][0]["payload"]["translatedText"]
        == "编辑写入"
    )

    font_response = client.patch(
        f"/api/v2/pages/{page_id}/document",
        headers={"Idempotency-Key": "editor-route-default-font"},
        json={
            "baseRevision": 2,
            "mutations": [],
            "defaultFontId": DEFAULT_FONT_ID,
        },
    )

    assert font_response.status_code == 200
    updated = font_response.get_json()["document"]
    assert updated["documentRevision"] == 3
    assert updated["defaultFontId"] == DEFAULT_FONT_ID

    invalid_font_response = client.patch(
        f"/api/v2/pages/{page_id}/document",
        headers={"Idempotency-Key": "editor-route-invalid-font"},
        json={
            "baseRevision": 3,
            "mutations": [
                {
                    "op": "patch",
                    "clientMutationId": "editor-route-invalid-font",
                    "bubbleId": bubble_id,
                    "fields": {
                        "fontId": "",
                        "translatedText": "不能写入无效字体",
                    },
                }
            ],
        },
    )

    assert invalid_font_response.status_code == 422
    unchanged = repository.get_page_document(page_id)
    assert unchanged["documentRevision"] == 3
    assert unchanged["bubbles"][0]["payload"]["translatedText"] == "编辑写入"


def test_page_reading_order_preserves_layer_order_and_tracks_bubble_changes(content_platform):
    data_root, engine, repository, _storage, importer, _book, chapter = content_platform
    imported, _ = _import(
        repository,
        importer,
        chapter_id=str(chapter["id"]),
        payload=_image_bytes((100, 80)),
        logical_path="reading-order.png",
        key="reading-order-image",
    )
    page_id = str(imported["page"]["id"])
    client = create_api_app(ApiSettings(
        data_root=data_root,
        identity=RuntimeIdentity(epoch_id="reading-order-test", epoch_token="test-only", test_mode=True),
        engine=engine,
    )).test_client()
    url = f"/api/v2/pages/{page_id}/document"

    def patch(key, revision, mutations=(), **fields):
        return client.patch(url, headers={"Idempotency-Key": key}, json={
            "baseRevision": revision, "mutations": list(mutations), **fields,
        })

    def create(marker, coords):
        return {"op": "create", "clientMutationId": marker,
                "fields": _bubble_fields(originalText=marker, coords=coords)}

    initial = patch("create", 1, (
        create("L1", [5, 6, 50, 60]),
        create("L2", [15, 25, 60, 70]),
        create("R1", [64, 8, 95, 65]),
    )).json["document"]
    assert "readingOrder" not in initial
    first, second, third = [bubble["bubbleId"] for bubble in initial["bubbles"]]
    assert patch("missing", 2, readingOrder=[third, first]).status_code == 422
    assert patch("duplicate", 2, readingOrder=[first, first, third]).status_code == 422
    order = [third, first, second]
    saved = patch("read-right-first", 2, readingOrder=order)
    assert saved.status_code == 200
    assert saved.json["document"]["readingOrder"] == order
    assert saved.json["document"]["isManuallyAnnotated"] is True
    assert saved.json["document"]["documentRevision"] == 3
    assert patch("read-right-first", 2, readingOrder=order).json == saved.json
    assert patch("stale", 2, readingOrder=[first, second, third]).status_code == 409
    assert [(row["bubbleId"], row["ordinal"], row["payload"])
            for row in saved.json["document"]["bubbles"]] == [
        (row["bubbleId"], row["ordinal"], row["payload"]) for row in initial["bubbles"]
    ]
    modified = patch("change-boxes", 3, (
        {"op": "delete", "clientMutationId": "remove", "bubbleId": first},
        create("R2", [61, 50, 90, 78]),
    )).json
    new_id = modified["mutationResults"][1]["bubbleId"]
    assert client.get(url).json["readingOrder"] == [third, second, new_id]
    assert "readingOrder" not in patch("automatic", 4, readingOrder=None).json["document"]


def test_content_routes_reject_scalar_coercion_and_missing_required_fields(
    content_platform,
) -> None:
    data_root, engine, repository, _storage, importer, book, chapter = (
        content_platform
    )
    imported, _ = _import(
        repository,
        importer,
        chapter_id=str(chapter["id"]),
        payload=_image_bytes((40, 60)),
        logical_path="strict-content-routes.png",
        key="strict-content-routes",
    )
    page_id = str(imported["page"]["id"])
    app = create_api_app(
        ApiSettings(
            data_root=data_root,
            identity=RuntimeIdentity(
                epoch_id="strict-content-routes-api",
                epoch_token="test-only",
                test_mode=True,
            ),
            engine=engine,
        )
    )
    client = app.test_client()
    calls = [
        lambda: client.put(
            f"/api/v2/books/{book['id']}",
            headers={"Idempotency-Key": "strict-book-boolean"},
            json={"clearCover": "yes"},
        ),
        lambda: client.post(
            "/api/v2/books/batch-tags",
            headers={"Idempotency-Key": "strict-batch-action"},
            json={"bookIds": [book["id"]], "tagIds": [], "action": {}},
        ),
        lambda: client.put(
            f"/api/v2/books/{book['id']}/chapters/order",
            headers={"Idempotency-Key": "strict-chapter-revision"},
            json={"orderedIds": [chapter["id"]], "baseRevision": True},
        ),
        lambda: client.get(
            f"/api/v2/chapters/{chapter['id']}/pages?all=perhaps"
        ),
        lambda: client.put(
            f"/api/v2/pages/{page_id}/source",
            headers={"Idempotency-Key": "strict-source-revision"},
            data={
                "file": (BytesIO(_image_bytes((40, 60))), "strict.png"),
            },
            content_type="multipart/form-data",
        ),
        lambda: client.patch(
            f"/api/v2/chapters/{chapter['id']}/settings-memory",
            headers={"Idempotency-Key": "strict-memory-revision"},
            json={"payload": {}, "baseRevision": "1"},
        ),
        lambda: client.patch(
            f"/api/v2/chapters/{chapter['id']}/last-visited-page",
            headers={"Idempotency-Key": "strict-last-page"},
            json={"pageId": {"value": page_id}},
        ),
        lambda: client.patch(
            f"/api/v2/pages/{page_id}/document",
            headers={"Idempotency-Key": "strict-document-revision"},
            json={"baseRevision": "1", "mutations": []},
        ),
        lambda: client.post(
            f"/api/v2/pages/{page_id}/bubbles",
            headers={"Idempotency-Key": "strict-bubble-fields"},
            json={"baseRevision": 1},
        ),
        lambda: client.post(
            "/api/v2/quick-workspace/promote",
            headers={"Idempotency-Key": "strict-promote-fields"},
            json={
                "mode": "new_book",
                "chapterTitle": "Chapter",
                "title": "Book",
                "bookId": book["id"],
            },
        ),
    ]

    try:
        for call in calls:
            response = call()
            assert response.status_code == 422, response.get_data(as_text=True)
            assert response.get_json()["error"]["code"] == "validation_error"
    finally:
        app.extensions["saber_v2_runtime"].close()


def test_chapter_review_tracks_page_identity_without_changing_artwork(content_platform):
    from src.backend_v2.auth.ownership import owner_scope
    from src.backend_v2.storage.schema import page_review_feedback

    root, engine, repository, _, importer, book, chapter = content_platform
    ids = []
    for i in (1, 2):
        result, _ = _import(repository, importer, chapter_id=chapter["id"], payload=_image_bytes((60, 80)),
                            logical_path=f"{i}.png", key=f"review-{i}")
        ids.append(result["page"]["id"])
    original = repository.get_page_summary(ids[0])
    app = create_api_app(ApiSettings(root, RuntimeIdentity("review", "test", True), engine))
    client = app.test_client()
    url = f"/api/v2/chapters/{chapter['id']}/review"
    note_url = f"/api/v2/pages/{ids[0]}/review-feedback"
    change = dict(baseRevision=0, documentRevision=1, text="左上对白\n稍微往下移")
    try:
        review = client.get(url).get_json()
        assert review["bookId"] == book["id"] and review["chapterId"] == chapter["id"]
        assert review["items"][0] == {"page": original, "feedback": None}
        for bad in (dict(text=None), dict(text="a" * 10001), dict(baseRevision=True), dict(comment="test")):
            assert client.put(note_url, json={**change, **bad}).status_code == 422
        with owner_scope(str(uuid.uuid4())):
            assert client.get(url).status_code == 404
            assert client.put(note_url, json=change).status_code == 404
        note = {"revision": 1, "documentRevision": 1, "text": change["text"]}
        assert client.put(note_url, json=change).get_json() == note
        assert client.put(note_url, json=change).get_json() == note
        assert client.put(note_url, json={**change, "text": "另一条"}).status_code == 409
        assert repository.get_page_summary(ids[0]) == original

        revision = repository.list_pages(chapter_id=chapter["id"])["pageOrderRevision"]
        repository.reorder_pages(chapter_id=chapter["id"], ordered_ids=ids[::-1], base_revision=revision)
        items = client.get(url).get_json()["items"]
        assert [row["feedback"] for row in items] == [None, note]
        assert items[1]["page"]["id"] == ids[0] and items[1]["page"]["ordinal"] == 2
        partial = client.get(url, query_string={"pages": "2"}).get_json()
        assert partial["items"] == items[1:] and partial["pageCount"] == 2
        assert client.get(url, query_string={"pages": "0"}).status_code == 422
        bootstrap = client.get("/api/v2/translation/bootstrap", query_string={
            "bookId": book["id"], "chapterId": chapter["id"], "pageLimit": 1,
        }).get_json()
        assert bootstrap["pages"]["nextCursor"] == 1
        assert [p["id"] for p in bootstrap["pages"]["items"]] == [ids[1]]
        repository.mutate_page_document(page_id=ids[0], base_revision=1, idempotency_key="review-edit",
            mutations=[dict(op="create", clientMutationId="insert", fields=_bubble_fields(coords=[1, 2, 42, 48]))])
        updated = client.get(url).get_json()["items"][1]
        assert updated["page"]["documentRevision"] == 2 and updated["feedback"] == note
        clear = dict(baseRevision=1, documentRevision=1, text="")
        assert client.put(note_url, json=clear).status_code == 409
        clear["documentRevision"] = 2
        assert client.put(note_url, json=clear).get_json() == dict(revision=2, documentRevision=2, text="")
        assert client.put(note_url, json={**clear, "text": "已被清除的旧意见"}).status_code == 409
        repository.delete_page(ids[0])
        assert client.put(note_url, json=clear).status_code == 404
        with engine.connect() as db:
            assert db.execute(select(page_review_feedback)).first() is None
    finally:
        app.extensions["saber_v2_runtime"].close()


def test_plan_page_source_bubble_and_render_status_routes(
    content_platform,
) -> None:
    data_root, engine, repository, _storage, importer, _book, chapter = (
        content_platform
    )
    imported, _ = _import(
        repository,
        importer,
        chapter_id=str(chapter["id"]),
        payload=_image_bytes((80, 120)),
        logical_path="plan-routes.png",
        key="plan-routes",
    )
    page_id = str(imported["page"]["id"])
    seeded, _ = repository.mutate_page_document(
        page_id=page_id,
        base_revision=1,
        mutations=[
            {
                "op": "create",
                "clientMutationId": "plan-source-existing-bubble",
                "fields": _bubble_fields(coords=[3, 4, 30, 40]),
            }
        ],
        idempotency_key="plan-source-existing-bubble",
    )
    assert seeded["document"]["bubbles"]
    assert seeded["document"]["isManuallyAnnotated"] is True
    app = create_api_app(
        ApiSettings(
            data_root=data_root,
            identity=RuntimeIdentity(
                epoch_id="test-plan-page-routes",
                epoch_token="test-only",
                test_mode=True,
            ),
            engine=engine,
        )
    )
    client = app.test_client()
    try:
        repository.save_page_review_feedback(page_id=page_id, base_revision=0,
                                             document_revision=seeded["document"]["documentRevision"], text="旧稿")
        replaced = client.put(
            f"/api/v2/pages/{page_id}/source",
            headers={"Idempotency-Key": "plan-source-replace"},
            data={
                "baseSourceRevision": "1",
                "file": (BytesIO(_image_bytes((96, 144))), "replacement.png"),
            },
            content_type="multipart/form-data",
        )
        assert replaced.status_code == 200
        assert repository.get_chapter_review(chapter["id"])["items"][0]["feedback"] is None
        assert "/api/v2/pages/<page_id>/replace-source" not in {
            rule.rule for rule in app.url_map.iter_rules()
        }
        with engine.connect() as connection:
            state = connection.execute(
                select(pages.c.detection_state).where(pages.c.id == page_id)
            ).scalar_one()
            bubble_count = len(
                connection.execute(
                    select(bubbles.c.id).where(bubbles.c.page_id == page_id)
                ).scalars().all()
            )
        assert state == "unprocessed"
        assert bubble_count == 0
        assert repository.get_page_document(page_id)["isManuallyAnnotated"] is False

        base_revision = replaced.get_json()["documentRevision"]
        created = client.post(
            f"/api/v2/pages/{page_id}/bubbles",
            headers={"Idempotency-Key": "plan-bubble-create"},
            json={
                "baseRevision": base_revision,
                "fields": _bubble_fields(
                    translatedText="后端气泡",
                    coords=[5, 6, 50, 60],
                    fontSize=20,
                ),
            },
        )
        assert created.status_code == 200
        created_payload = created.get_json()
        bubble_id = created_payload["mutationResults"][0]["bubbleId"]

        render_status = client.get(
            f"/api/v2/pages/{page_id}/render-status"
        )
        assert render_status.status_code == 200
        assert render_status.get_json()["pageId"] == page_id
        assert render_status.get_json()["cleanUrl"] is None
        assert render_status.get_json()["documentRevision"] == (
            created_payload["document"]["documentRevision"]
        )

        patched = client.patch(
            f"/api/v2/pages/{page_id}/bubbles/{bubble_id}",
            headers={"Idempotency-Key": "plan-bubble-patch"},
            json={
                "baseRevision": created_payload["document"]["documentRevision"],
                "fields": {"translatedText": "修改后"},
            },
        )
        assert patched.status_code == 200
        patched_payload = patched.get_json()
        assert patched_payload["document"]["bubbles"][0]["payload"][
            "translatedText"
        ] == "修改后"

        deleted = client.delete(
            f"/api/v2/pages/{page_id}/bubbles/{bubble_id}",
            headers={"Idempotency-Key": "plan-bubble-delete"},
            json={
                "baseRevision": patched_payload["document"][
                    "documentRevision"
                ]
            },
        )
        assert deleted.status_code == 200
        assert deleted.get_json()["document"]["bubbles"] == []
        with engine.connect() as connection:
            assert connection.execute(
                select(pages.c.detection_state).where(pages.c.id == page_id)
            ).scalar_one() == "processed"
    finally:
        app.extensions["saber_v2_runtime"].close()


def test_page_document_command_is_idempotent_and_propagates_style(
    content_platform,
) -> None:
    _root, _engine, repository, _storage, importer, _book, chapter = content_platform
    imported, _ = _import(
        repository,
        importer,
        chapter_id=str(chapter["id"]),
        payload=_image_bytes((50, 50)),
        logical_path="idempotent-document.png",
        key="idempotent-document",
    )
    page_id = str(imported["page"]["id"])
    command = {
        "page_id": page_id,
        "base_revision": 1,
        "mutations": [
            {
                "op": "create",
                "clientMutationId": "document-command-create",
                "fields": _bubble_fields(translatedText="hello", strokeWidth=0.1),
            }
        ],
        "idempotency_key": "document-command",
        "page_style_defaults_patch": {
            "autoFontSize": False,
            "fontSize": 30,
            "strokeWidth": 1.2,
        },
        "propagate_style_fields": ["fontSize", "strokeWidth"],
    }
    first, replayed = repository.mutate_page_document(**command)
    assert replayed is False
    first_document = first["document"]
    assert first_document["documentRevision"] == 2
    assert first_document["pageStyleDefaults"]["fontSize"] == 30
    assert first_document["bubbles"][0]["payload"]["fontSize"] == 30
    assert first_document["pageStyleDefaults"]["strokeWidth"] == 1.2
    assert first_document["bubbles"][0]["payload"]["strokeWidth"] == 1.2
    assert repository.get_page_document(page_id)["bubbles"][0]["payload"]["strokeWidth"] == 1.2
    assert first["mutationResults"][0]["clientMutationId"] == (
        "document-command-create"
    )

    replay, replayed = repository.mutate_page_document(**command)
    assert replayed is True
    assert replay == first

    with pytest.raises(IdempotencyConflict):
        repository.mutate_page_document(
            **{
                **command,
                "page_style_defaults_patch": {"fontSize": 31},
            }
        )


@pytest.mark.parametrize(
    "sample, enabled, width, manual, expected",
    [
        ([251, 252, 253], True, 3, "#223344", "#223344"),
        ([251, 252, 253], False, 3, "#223344", "#FBFCFD"),
        ([251, 252, 253], True, 0, "#223344", "#FBFCFD"),
        ([251, 252, 253], True, 3, "#EEEEEE", "#FBFCFD"),
        ([255, 245, 25], True, 3, "#223344", "#FFF519"),
        (None, True, 3, "#223344", "#775533"),
    ],
)
def test_auto_color_preserves_samples_and_the_selected_outline(
    sample, enabled, width, manual, expected,
) -> None:
    payload = _bubble_fields(
        textColor="#775533", autoFgColor=sample, autoBgColor=[10, 11, 12],
        strokeColor="#FFFFFF", strokeEnabled=enabled, strokeWidth=width,
    )
    original = dict(payload)
    apply_automatic_colors(payload, {"useAutoTextColor": True, "textColor": manual})
    assert payload == {**original, "textColor": expected, "fillColor": "#0A0B0C"}


@pytest.mark.parametrize("stroke, expected", [("#FFFFFF", "#010203"), ("#000000", "#FFCC99")])
def test_document_mutation_materializes_auto_style_before_render_projection(
    content_platform, stroke, expected,
) -> None:
    _root, engine, repository, storage, importer, _book, chapter = (
        content_platform
    )
    imported, _ = _import(
        repository,
        importer,
        chapter_id=str(chapter["id"]),
        payload=_image_bytes((160, 120)),
        logical_path="auto-style.png",
        key="auto-style",
    )
    page_id = str(imported["page"]["id"])
    document, _ = repository.mutate_page_document(
        page_id=page_id,
        base_revision=1,
        mutations=[
            {
                "op": "create",
                "clientMutationId": "auto-style-create-bubble",
                "fields": _bubble_fields(
                    translatedText="自动样式",
                    coords=[0, 0, 120, 80],
                    strokeColor="#FFFFFF",
                    autoFgColor=[1, 2, 3],
                    autoBgColor=[10, 11, 12],
                ),
            }
        ],
        idempotency_key="auto-style-create",
        page_style_defaults_patch={
            "autoFontSize": True,
            "layoutDirection": "auto",
            "useAutoTextColor": True,
            "textColor": "#FFCC99",
            "strokeEnabled": True,
            "strokeWidth": 2,
            "strokeColor": stroke,
        },
        propagate_style_fields=[
            "fontSize",
            "layoutDirection",
            "textColor",
            "fillColor",
            "strokeColor",
            "strokeWidth",
            "strokeEnabled",
        ],
    )
    document = document["document"]
    persisted_payload = document["bubbles"][0]["payload"]
    assert persisted_payload["textDirection"] == "horizontal"
    assert persisted_payload["strokeColor"].upper() == stroke
    assert persisted_payload["textColor"].upper() == expected
    assert persisted_payload["fillColor"] == "#0A0B0C"
    assert persisted_payload["fontSize"] > 12

    with engine.connect() as connection:
        projected = materialize_render_payloads(
            connection,
            storage,
            page_id,
        )

    _bubble_id, persisted, render_payload = projected[0]
    assert persisted["textDirection"] == "horizontal"
    assert persisted["textColor"].upper() == expected
    assert persisted["fillColor"] == "#0A0B0C"
    assert persisted["fontSize"] == persisted_payload["fontSize"]
    assert render_payload["fontFamily"]
    assert "00000000-0000-0000-0000-000000000010" not in str(
        render_payload["fontFamily"]
    )

    manual, _ = repository.mutate_page_document(
        page_id=page_id,
        base_revision=2,
        mutations=[],
        idempotency_key="auto-style-manual",
        page_style_defaults_patch={
            "useAutoTextColor": False,
            "textColor": "#123456",
            "fillColor": "#ABCDEF",
        },
        propagate_style_fields=["textColor", "fillColor"],
    )
    manual = manual["document"]
    manual_payload = manual["bubbles"][0]["payload"]
    assert manual["pageStyleDefaults"]["useAutoTextColor"] is False
    assert manual_payload["textColor"] == "#123456"
    assert manual_payload["fillColor"] == "#ABCDEF"
    assert manual_payload["autoFgColor"] == [1, 2, 3]
    assert manual_payload["autoBgColor"] == [10, 11, 12]


def test_render_projection_rejects_malformed_page_style(
    content_platform,
) -> None:
    _root, engine, repository, storage, importer, _book, chapter = (
        content_platform
    )
    imported, _ = _import(
        repository,
        importer,
        chapter_id=str(chapter["id"]),
        payload=_image_bytes((40, 40)),
        logical_path="render-schema.png",
        key="render-schema",
    )
    page_id = str(imported["page"]["id"])
    with engine.begin() as connection:
        connection.execute(
            update(pages)
            .where(pages.c.id == page_id)
            .values(page_style_defaults_json="[]")
        )

    with engine.connect() as connection:
        with pytest.raises(ValueError, match="page text style must be an object"):
            materialize_render_payloads(connection, storage, page_id)


def test_quick_workspace_promote_moves_relations_without_moving_assets(
    content_platform,
) -> None:
    _root, engine, repository, _storage, importer, _book, _chapter = content_platform
    quick = repository.list_chapters(QUICK_WORKSPACE_BOOK_ID)
    quick_chapter_id = str(quick["chapters"][0]["id"])
    imported, _ = _import(
        repository,
        importer,
        chapter_id=quick_chapter_id,
        payload=_image_bytes((40, 60)),
        logical_path="quick.png",
        key="quick",
    )
    with engine.connect() as connection:
        source_path_before = connection.execute(
            select(assets.c.relative_path)
            .join(page_assets, page_assets.c.asset_id == assets.c.id)
            .where(
                page_assets.c.page_id == imported["page"]["id"],
                page_assets.c.role == "source",
            )
        ).scalar_one()

    promoted = repository.promote_quick_workspace(
        chapter_title="Saved Chapter",
        new_book_title="Saved Book",
    )
    assert promoted["chapterId"] == quick_chapter_id
    with engine.connect() as connection:
        moved = connection.execute(
            select(chapters.c.book_id, chapters.c.title).where(
                chapters.c.id == quick_chapter_id
            )
        ).one()
        source_path_after = connection.execute(
            select(assets.c.relative_path)
            .join(page_assets, page_assets.c.asset_id == assets.c.id)
            .where(
                page_assets.c.page_id == imported["page"]["id"],
                page_assets.c.role == "source",
            )
        ).scalar_one()
    assert moved == (promoted["bookId"], "Saved Chapter")
    assert source_path_after == source_path_before
    assert repository.list_chapters(QUICK_WORKSPACE_BOOK_ID)["chapters"] == [
        {
            "id": promoted["quickChapterId"],
            "ordinal": 1,
            "title": "快速翻译",
            "pageCount": 0,
            "pageOrderRevision": 1,
        }
    ]


def test_quick_workspace_promote_route_uses_explicit_mode_contract(
    content_platform,
) -> None:
    data_root, engine, repository, _storage, importer, _book, _chapter = (
        content_platform
    )
    quick_chapter_id = str(
        repository.list_chapters(QUICK_WORKSPACE_BOOK_ID)["chapters"][0][
            "id"
        ]
    )
    _import(
        repository,
        importer,
        chapter_id=quick_chapter_id,
        payload=_image_bytes((40, 60)),
        logical_path="route-quick.png",
        key="route-quick",
    )
    app = create_api_app(
        ApiSettings(
            data_root=data_root,
            identity=RuntimeIdentity(
                epoch_id="quick-promote-api",
                epoch_token="test-token",
                test_mode=True,
            ),
            engine=engine,
        )
    )
    try:
        response = app.test_client().post(
            "/api/v2/quick-workspace/promote",
            headers={"Idempotency-Key": "promote-route"},
            json={
                "mode": "new_book",
                "title": "Route Book",
                "chapterTitle": "Route Chapter",
            },
        )
    finally:
        app.extensions["saber_v2_runtime"].close()

    assert response.status_code == 200
    payload = response.get_json()
    assert payload["chapterId"] == quick_chapter_id
    assert repository.get_book(str(payload["bookId"]))["title"] == "Route Book"


def test_quick_workspace_promote_rejects_duplicate_destinations(
    content_platform,
) -> None:
    _root, _engine, repository, _storage, importer, book, _chapter = (
        content_platform
    )
    quick_chapter_id = str(
        repository.list_chapters(QUICK_WORKSPACE_BOOK_ID)["chapters"][0][
            "id"
        ]
    )
    _import(
        repository,
        importer,
        chapter_id=quick_chapter_id,
        payload=_image_bytes((40, 60)),
        logical_path="duplicate-quick.png",
        key="duplicate-quick",
    )

    with pytest.raises(ValueError, match="new book title already exists"):
        repository.promote_quick_workspace(
            chapter_title="Saved Chapter",
            new_book_title=str(book["title"]),
        )

    with pytest.raises(ValueError, match="chapter title already exists"):
        repository.promote_quick_workspace(
            chapter_title="Chapter",
            target_book_id=str(book["id"]),
        )


def test_content_tag_filters_and_batch_updates_reject_duplicate_ids(
    content_platform,
) -> None:
    _root, _engine, repository, _storage, _importer, book, _chapter = (
        content_platform
    )
    tag = repository.create_tag(name="Strict", color="#112233")

    with pytest.raises(ValueError, match="tagIds must contain unique IDs"):
        repository.list_books(tag_ids=(str(tag["id"]), str(tag["id"])))
    with pytest.raises(ValueError, match="tagIds must contain unique IDs"):
        repository.batch_update_tags(
            book_ids=[str(book["id"])],
            tag_ids=[str(tag["id"]), str(tag["id"])],
            action="add",
        )


def test_quick_workspace_promote_rejects_malformed_constraints(
    content_platform,
) -> None:
    _root, engine, repository, _storage, _importer, _book, _chapter = (
        content_platform
    )
    with engine.begin() as connection:
        connection.execute(
            update(translation_constraints)
            .where(
                translation_constraints.c.book_id == QUICK_WORKSPACE_BOOK_ID
            )
            .values(payload_json="[]")
        )

    with pytest.raises(ValueError, match="translation constraints must be an object"):
        repository.promote_quick_workspace(
            chapter_title="Current only",
            new_book_title="No migration",
        )
    assert repository.list_books(search="No migration") == []

@pytest.mark.parametrize("blocker", ("job", "operation"))
def test_quick_workspace_reset_and_promote_reject_every_active_work_kind(
    content_platform,
    blocker: str,
) -> None:
    _root, engine, repository, _storage, importer, _book, _chapter = (
        content_platform
    )
    quick_chapter_id = str(
        repository.list_chapters(QUICK_WORKSPACE_BOOK_ID)["chapters"][0][
            "id"
        ]
    )
    imported, _ = _import(
        repository,
        importer,
        chapter_id=quick_chapter_id,
        payload=_image_bytes((32, 48)),
        logical_path=f"{blocker}.png",
        key=f"quick-{blocker}",
    )
    if blocker == "job":
        with engine.begin() as connection:
            connection.execute(
                insert(jobs).values(
                    id="quick-active-job",
                    kind="export",
                    status="queued",
                    book_id=QUICK_WORKSPACE_BOOK_ID,
                    chapter_id=quick_chapter_id,
                    config_json="{}",
                    latest_progress_json=_stored_job_progress(),
                )
            )
    elif blocker == "operation":
        with engine.begin() as connection:
            connection.execute(
                insert(operations).values(
                    id="quick-active-operation",
                    kind="page_detect",
                    executor_role="worker",
                    status="pending",
                    page_id=imported["page"]["id"],
                    base_revision=1,
                    request_json="{}",
                )
            )
    with pytest.raises(ContentLocked):
        repository.reset_quick_workspace()
    with pytest.raises(ContentLocked):
        repository.promote_quick_workspace(
            chapter_title="Blocked",
            new_book_title="Blocked Book",
        )


def test_quick_workspace_reset_clears_pages_and_constraints(
    content_platform,
) -> None:
    _root, _engine, repository, _storage, importer, _book, _chapter = (
        content_platform
    )
    quick_chapter_id = str(
        repository.list_chapters(QUICK_WORKSPACE_BOOK_ID)["chapters"][0][
            "id"
        ]
    )
    _import(
        repository,
        importer,
        chapter_id=quick_chapter_id,
        payload=_image_bytes((32, 48)),
        logical_path="reset.png",
        key="quick-reset",
    )
    repository.update_constraints(
        book_id=QUICK_WORKSPACE_BOOK_ID,
        payload={
            "glossary": {
                "enabled": True,
                "autoExtractEnabled": False,
                "autoExtractPrompt": "提取术语：{ocr_text}",
                "entries": [
                    {
                        "source": "Saber",
                        "target": "阿尔托莉雅",
                        "note": "",
                        "matchMode": "text",
                    }
                ],
            },
            "nonTranslate": {
                "enabled": True,
                "entries": [
                    {
                        "pattern": "Excalibur",
                        "note": "",
                        "matchMode": "text",
                    }
                ],
            },
        },
        base_revision=1,
    )

    reset = repository.reset_quick_workspace()

    assert reset["chapterId"] != quick_chapter_id
    assert repository.list_pages(chapter_id=reset["chapterId"])["items"] == []
    assert (
        repository.get_constraints(QUICK_WORKSPACE_BOOK_ID)["payload"]
        == empty_translation_constraints()
    )


def test_translation_constraints_preserve_cleared_auto_extract_prompt(content_platform) -> None:
    _root, _engine, repository, _storage, _importer, book, _chapter = content_platform
    payload = empty_translation_constraints()
    payload["glossary"]["autoExtractPrompt"] = ""
    repository.update_constraints(
        book_id=str(book["id"]), base_revision=1, payload=payload,
    )
    assert repository.get_constraints(str(book["id"]))["payload"]["glossary"]["autoExtractPrompt"] == ""


def test_translation_constraints_validate_regex_and_reject_duplicate_rows(
    content_platform,
) -> None:
    _root, _engine, repository, _storage, _importer, book, _chapter = (
        content_platform
    )
    payload = empty_translation_constraints()
    payload["glossary"]["enabled"] = True
    payload["glossary"]["entries"] = [
        {
            "source": "Saber",
            "target": "阿尔托莉雅",
            "note": "",
            "matchMode": "text",
        },
        {
            "source": "Saber",
            "target": "阿尔托莉雅",
            "note": "",
            "matchMode": "text",
        },
    ]
    with pytest.raises(ValueError, match="duplicates an earlier glossary entry"):
        repository.update_constraints(
            book_id=str(book["id"]),
            base_revision=1,
            payload=payload,
        )

    invalid = empty_translation_constraints()
    invalid["nonTranslate"]["enabled"] = True
    invalid["nonTranslate"]["entries"] = [
        {
            "pattern": "[unterminated",
            "note": "",
            "matchMode": "regex",
        }
    ]
    with pytest.raises(ValueError, match="invalid regular expression"):
        repository.update_constraints(
            book_id=str(book["id"]),
            base_revision=2,
            payload=invalid,
        )


def test_translation_constraints_have_no_entry_count_gate() -> None:
    payload = empty_translation_constraints()
    payload["glossary"]["entries"] = [
        {
            "source": f"source-{index}",
            "target": f"target-{index}",
            "note": "",
            "matchMode": "text",
        }
        for index in range(10_001)
    ]

    validated = validate_translation_constraints(payload)

    assert len(validated["glossary"]["entries"]) == 10_001


def test_promote_to_existing_book_keeps_destination_constraints_and_resets_quick(
    content_platform,
) -> None:
    _root, _engine, repository, _storage, importer, book, _chapter = (
        content_platform
    )
    quick_chapter_id = str(
        repository.list_chapters(QUICK_WORKSPACE_BOOK_ID)["chapters"][0][
            "id"
        ]
    )
    _import(
        repository,
        importer,
        chapter_id=quick_chapter_id,
        payload=_image_bytes((32, 48)),
        logical_path="existing.png",
        key="quick-existing",
    )
    repository.update_constraints(
        book_id=QUICK_WORKSPACE_BOOK_ID,
        payload={
            "glossary": {
                "enabled": True,
                "autoExtractEnabled": False,
                "autoExtractPrompt": "提取术语：{ocr_text}",
                "entries": [
                    {
                        "source": "Quick",
                        "target": "快速",
                        "note": "",
                        "matchMode": "text",
                    }
                ],
            },
            "nonTranslate": {"enabled": False, "entries": []},
        },
        base_revision=1,
    )
    repository.update_constraints(
        book_id=str(book["id"]),
        payload={
            "glossary": {
                "enabled": True,
                "autoExtractEnabled": False,
                "autoExtractPrompt": "提取术语：{ocr_text}",
                "entries": [
                    {
                        "source": "Library",
                        "target": "书架",
                        "note": "",
                        "matchMode": "text",
                    }
                ],
            },
            "nonTranslate": {
                "enabled": True,
                "entries": [
                    {
                        "pattern": "Keep",
                        "note": "",
                        "matchMode": "text",
                    }
                ],
            },
        },
        base_revision=1,
    )

    promoted = repository.promote_quick_workspace(
        chapter_title="Imported",
        target_book_id=str(book["id"]),
    )

    assert promoted["chapterId"] == quick_chapter_id
    assert repository.get_constraints(str(book["id"]))["payload"] == {
        "glossary": {
            "enabled": True,
            "autoExtractEnabled": False,
            "autoExtractPrompt": "提取术语：{ocr_text}",
            "entries": [
                {
                    "source": "Library",
                    "target": "书架",
                    "note": "",
                    "matchMode": "text",
                }
            ],
        },
        "nonTranslate": {
            "enabled": True,
            "entries": [
                {
                    "pattern": "Keep",
                    "note": "",
                    "matchMode": "text",
                }
            ],
        },
    }
    assert (
        repository.get_constraints(QUICK_WORKSPACE_BOOK_ID)["payload"]
        == empty_translation_constraints()
    )
