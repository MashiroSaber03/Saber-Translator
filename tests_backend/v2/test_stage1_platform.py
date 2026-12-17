from __future__ import annotations

from src.backend_v2.storage.defaults import DEFAULT_FONT_ID

from datetime import timedelta
from io import BytesIO
import json
from copy import deepcopy
import logging
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
from uuid import uuid4

import httpx
import pytest
from flask import Flask
from fontTools.ttLib import TTCollection, TTFont
from sqlalchemy import event, insert, select, text, update

from src.backend_v2.runtime_profile import PROFILE_ENV, resolve_runtime_profile
from src.backend_v2.storage.assets import AssetQuotaExceeded, AssetStorageService
from src.backend_v2.storage import font_files
from src.backend_v2.storage.font_files import bundled_font_files
from src.backend_v2.storage.consistency import ConsistencyChecker
from src.backend_v2.storage.database import (
    create_sqlite_engine,
    immediate_transaction,
)
from src.backend_v2.storage.defaults import (
    DEFAULT_BROWSER_DOM_AGENT,
    DEFAULT_INSIGHT_SETTINGS,
    DEFAULT_WEB_IMPORT_SETTINGS,
    default_translation_settings,
)
from src.backend_v2.storage.epochs import (
    EpochRegistration,
    ProcessEpochRepository,
    hash_epoch_token,
    utcnow,
)
from src.backend_v2.storage.lifecycle import (
    initialize_database,
    schema_smoke_test,
)
from src.backend_v2.storage.platform_repositories import (
    CredentialEdit,
    FontRepository,
    PromptMutation,
    PromptRepository,
    ProviderRateLimiter,
    ProviderSettingMutation,
    RevisionConflict,
    SettingMutation,
    SettingsRepository,
)
from src.backend_v2.storage.schema import (
    app_settings,
    assets,
    books,
    bubbles,
    chapter_write_locks,
    chapters,
    credential_versions,
    credentials,
    fonts,
    idempotency_records,
    jobs,
    metadata,
    object_commit_journal,
    operation_events,
    operations,
    pages,
    page_assets,
    platform_config,
    process_epochs,
    render_requests,
    transient_requests,
)


LOCAL_PROFILE = resolve_runtime_profile("local")
from src.backend_v2.storage.seeding import (
    QUICK_WORKSPACE_BOOK_ID,
    QUICK_WORKSPACE_CHAPTER_ID,
    seed_system_records,
)
from src.storage_migrator.contracts import StorageError
from src.storage_migrator.control import (
    DataRootAlreadyLocked,
    DataRootLock,
)
from src.backend_v2.settings.validation import (
    compose_editable_settings,
    setting_storage_payload,
    validate_credential_secret,
    validate_provider_setting_payload,
    validate_setting_payload,
)
from src.backend_v2.settings.diagnostics import (
    ProviderDiagnosticUnavailable,
    ProviderDiagnostics,
)
from src.backend_v2.settings.routes import create_settings_blueprint
from src.backend_v2.worker.maintenance import WorkerMaintenance
from src.shared import constants as shared_constants
from tests_backend.v2.online_model_fixture import add_model_card


def _stored_job_progress(status: str) -> str:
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
def platform(tmp_path: Path):
    data_root = tmp_path / "data-v2"
    data_root.mkdir()
    engine = create_sqlite_engine(data_root / "saber.sqlite3")
    metadata.create_all(engine)
    try:
        yield data_root, engine
    finally:
        engine.dispose()


def test_provider_parameters_have_one_persistent_owner(platform) -> None:
    _root, engine = platform
    repository = SettingsRepository(engine)
    payload = default_translation_settings()
    card = add_model_card(repository, "custom", "first-model", "text", base_url="https://example.com/v1")
    payload["translation"]["provider"] = card
    repository.save_transaction(
        settings=(SettingMutation("translation", payload, 0),),
        providers=(ProviderSettingMutation(
            domain="translation", provider=card, base_revision=0,
            payload={"translationMode": "single"},
        ),),
    )
    with engine.connect() as connection:
        stored = json.loads(connection.execute(
            select(app_settings.c.payload_json).where(app_settings.c.domain == "translation")
        ).scalar_one())
    assert stored["translation"]["provider"] == card
    assert "modelName" not in stored["translation"]
    catalog = repository.load(domains=("online_models",))["settings"][0]
    catalog["payload"]["models"][0]["modelName"] = "second-model"
    repository.save_transaction(settings=(SettingMutation("online_models", catalog["payload"], catalog["revision"]),))
    document = repository.load(domains=("translation",))
    selected = document["settings"][0]
    assert selected["revision"] == 1
    assert selected["payload"]["translation"]["modelName"] == "second-model"
    assert document["providerSettings"][0]["payload"]["translationMode"] == "single"
    assert document["providerSettings"][0]["revision"] == 1


@pytest.mark.parametrize("domain,editable,section,provider_domain", [
    ("translation", default_translation_settings(), "translation", "translation"),
    ("translation", default_translation_settings(), "hqTranslation", "hq"),
    ("translation", default_translation_settings(), "pluginAgent", "plugin_agent"),
    ("translation", default_translation_settings(), "aiVisionOcr", "ai_vision_ocr"),
    ("browser_dom_agent", DEFAULT_BROWSER_DOM_AGENT, None, "browser_dom_agent"),
    ("web_import", DEFAULT_WEB_IMPORT_SETTINGS, "agent", "web_import_agent"),
])
def test_provider_parameters_are_read_only_from_the_provider_source(
    domain, editable, section, provider_domain,
) -> None:
    stored = setting_storage_payload(domain, editable)
    expected = compose_editable_settings(domain, stored)
    embedded = deepcopy(stored)
    selected = embedded[section] if section else embedded
    selected["modelName"] = "must-not-be-read-from-main-settings"
    with pytest.raises(ValueError):
        compose_editable_settings(domain, embedded)

    composed = compose_editable_settings(domain, stored, {
        (provider_domain, selected["provider"]): {"modelName": "provider-model"},
    })
    assert (composed[section] if section else composed)["modelName"] == "provider-model"
    assert selected["modelName"] == "must-not-be-read-from-main-settings"
    assert compose_editable_settings(domain, stored) == expected


def test_settings_load_uses_the_page_style_contract(platform) -> None:
    _root, engine = platform
    seed_system_records(engine)
    repository = SettingsRepository(engine)
    assert repository.load(domains=("text_style_defaults",))["settings"][0]["payload"]["fontFamily"]
    with engine.begin() as connection:
        connection.execute(
            update(app_settings)
            .where(app_settings.c.domain == "text_style_defaults")
            .values(payload_json="{}")
        )
    with pytest.raises(ValueError, match="text_style_defaults is missing"):
        repository.load(domains=("text_style_defaults",))


def test_failed_initialization_does_not_publish_a_runtime_profile(tmp_path, monkeypatch) -> None:
    import src.backend_v2.storage.lifecycle as lifecycle

    data_root = tmp_path / "failed-bootstrap"
    def fail_seed(*args, **kwargs):
        raise RuntimeError("initial defaults could not be saved")

    with monkeypatch.context() as patch:
        patch.setattr(lifecycle, "seed_system_records", fail_seed)
        with pytest.raises(RuntimeError, match="initial defaults"):
            initialize_database(data_root)

    assert not (data_root / "saber.sqlite3").exists()
    assert initialize_database(data_root).created


def test_launcher_initialization_seeds_one_persistent_quick_workspace(
    tmp_path: Path,
) -> None:
    data_root = tmp_path / "data-v2"
    (data_root / "runtime").mkdir(parents=True)
    first = initialize_database(data_root)
    assert first.created is True
    schema_smoke_test(first.database_path)

    engine = create_sqlite_engine(first.database_path)
    with engine.connect() as connection:
        quick_books = connection.execute(
            select(books.c.id).where(books.c.kind == "quick_workspace")
        ).scalars().all()
        quick_chapters = connection.execute(
            select(chapters.c.id).where(chapters.c.book_id == quick_books[0])
        ).scalars().all()
        seeded_fonts = connection.execute(
            select(
                fonts.c.id,
                fonts.c.relative_path,
                fonts.c.display_name,
            ).where(fonts.c.owner_user_id.is_(None))
        ).mappings().all()
        seeded_setting_domains = set(
            connection.execute(select(app_settings.c.domain)).scalars()
        )
    engine.dispose()
    assert quick_books == [QUICK_WORKSPACE_BOOK_ID]
    assert quick_chapters == [QUICK_WORKSPACE_CHAPTER_ID]
    assert seeded_setting_domains == {
        "online_models",
        "export_preferences",
        "insight",
        "text_style_defaults",
        "translation",
        "web_import",
        "workflow_preferences",
    }
    default_font = next(
        font for font in bundled_font_files() if font.id == DEFAULT_FONT_ID
    )
    assert default_font.path.name == "思源黑体SourceHanSansK-Bold.TTF"
    assert default_font.display_name == "思源黑体"
    assert {
        (str(row["id"]), str(row["relative_path"]), str(row["display_name"]))
        for row in seeded_fonts
    } == {
        (font.id, font.relative_path, font.display_name)
        for font in bundled_font_files()
    }

    second = initialize_database(data_root)
    assert second.created is False

    engine = create_sqlite_engine(second.database_path)
    try:
        listed_fonts = FontRepository(engine).list()
        assert len(listed_fonts) == len(bundled_font_files())
        assert listed_fonts[0]["isDefault"] is True
        assert listed_fonts[0]["displayName"] == "思源黑体"
    finally:
        engine.dispose()


def test_bundled_font_catalog_uses_an_available_font_when_preferred_is_absent(
    tmp_path: Path,
    monkeypatch,
) -> None:
    font_root = tmp_path / "fonts"
    font_root.mkdir()
    fallback = font_root / "CustomDefault.ttf"
    fallback.write_bytes(b"custom-font")
    (font_root / "OtherFont.otf").write_bytes(b"other-font")
    monkeypatch.setattr(font_files, "resource_path", lambda _: str(font_root))
    catalog = bundled_font_files()
    default_font = next(font for font in catalog if font.id == DEFAULT_FONT_ID)
    assert default_font.path == fallback
    assert initialize_database(tmp_path / "data-v2").created is True


def test_storage_initialization_does_not_reseed_builtin_font_metadata(
    tmp_path: Path,
) -> None:
    data_root = tmp_path / "data-v2"
    data_root.mkdir()
    initialized = initialize_database(data_root)
    engine = create_sqlite_engine(initialized.database_path)
    with engine.begin() as connection:
        connection.execute(
            update(fonts)
            .where(fonts.c.id == DEFAULT_FONT_ID)
            .values(display_name="默认字体")
        )
    engine.dispose()

    assert initialize_database(data_root).created is False
    engine = create_sqlite_engine(initialized.database_path)
    try:
        with engine.connect() as connection:
            assert connection.execute(
                select(fonts.c.display_name).where(fonts.c.id == DEFAULT_FONT_ID)
            ).scalar_one() == "默认字体"
    finally:
        engine.dispose()


def test_storage_initialization_rejects_invalid_database_without_rewriting_it(
    tmp_path: Path,
) -> None:
    data_root = tmp_path / "data-v2"
    data_root.mkdir()
    database_path = data_root / "saber.sqlite3"
    with sqlite3.connect(database_path) as connection:
        connection.execute("CREATE TABLE sentinel(value TEXT NOT NULL)")
        connection.execute("INSERT INTO sentinel VALUES ('untouched')")

    with pytest.raises(StorageError, match="数据库缺少有效的运行模式信息"):
        initialize_database(data_root)

    with sqlite3.connect(database_path) as connection:
        assert connection.execute("SELECT value FROM sentinel").fetchall() == [
            ("untouched",)
        ]


def test_storage_data_root_cannot_be_reused_by_the_other_profile(
    tmp_path: Path,
) -> None:
    data_root = tmp_path / "data-v2"
    data_root.mkdir()
    initialized = initialize_database(data_root, profile_name="public")

    with pytest.raises(StorageError, match="属于 public 模式"):
        initialize_database(data_root, profile_name="local")

    reopened = initialize_database(data_root, profile_name="public")
    assert reopened.database_path == initialized.database_path
    assert reopened.created is False


def test_storage_initialization_rejects_extra_nonformal_tables(
    tmp_path: Path,
) -> None:
    data_root = tmp_path / "data-v2"
    (data_root / "runtime").mkdir(parents=True)
    initialized = initialize_database(data_root)
    with sqlite3.connect(initialized.database_path) as connection:
        connection.execute("CREATE TABLE retired_payload(value TEXT NOT NULL)")

    with pytest.raises(RuntimeError, match="unexpected=.*retired_payload"):
        initialize_database(data_root)


def test_insight_layers_use_one_page_count_and_a_fixed_final_summary():
    payload = deepcopy(DEFAULT_INSIGHT_SETTINGS)
    layers = payload["analysis"]["batch"]["layers"]
    assert [x["unitsPerGroup"] for x in layers] == [5, 5, 0]
    layers[0]["unitsPerGroup"] = 21
    layers[1:2] = [{"name": f"Layer {i}", "unitsPerGroup": 101 + i} for i in range(7)]
    validated = validate_setting_payload("insight", payload)
    assert validated["analysis"]["batch"]["layers"] == layers
    for index, units in ((0, 0), (1, 0), (-1, 1)):
        bad = deepcopy(payload)
        bad["analysis"]["batch"]["layers"][index]["unitsPerGroup"] = units
        with pytest.raises(ValueError):
            validate_setting_payload("insight", bad)
    layers.clear()
    with pytest.raises(ValueError, match="at least 2 layers"):
        validate_setting_payload("insight", payload)


@pytest.mark.parametrize("preset,expected", [
    ("simple", [8, 0]), ("standard", [8, 5, 0]), ("chapter_based", [8, 5, 0]),
    ("full", [8, 5, 5, 0]), ("custom", [8, 10, 0]),
])
def test_existing_insight_batch_settings_load_as_layers(preset, expected):
    payload = deepcopy(DEFAULT_INSIGHT_SETTINGS)
    payload["analysis"]["batch"] = {
        "architecturePreset": preset, "pagesPerBatch": 8, "contextBatchCount": 0,
        "customLayers": [{"name": f"层{i}", "unitsPerGroup": n, "alignToChapter": True}
                         for i, n in enumerate([5, 10, 0])],
    }
    validated = validate_setting_payload("insight", payload)
    batch = validated["analysis"]["batch"]
    assert set(batch) == {"layers", "contextBatchCount"}
    assert [x["unitsPerGroup"] for x in batch["layers"]] == expected
    assert batch["contextBatchCount"] == 0
    assert all(set(x) == {"name", "unitsPerGroup"} for x in batch["layers"])


def test_invalid_legacy_insight_layer_is_a_settings_error():
    payload = deepcopy(DEFAULT_INSIGHT_SETTINGS)
    payload["analysis"]["batch"] = {
        "architecturePreset": "custom", "pagesPerBatch": 5, "contextBatchCount": 3,
        "customLayers": [{"name": "批量分析", "unitsPerGroup": 5}, {}, {"name": "全书总结", "unitsPerGroup": 0}],
    }
    with pytest.raises(ValueError, match="layers"):
        validate_setting_payload("insight", payload)


@pytest.mark.parametrize("image_format", [None, "jpeg", "png"])
def test_export_preferences_accept_the_current_and_legacy_contract(image_format) -> None:
    payload = {"preserveOriginalFilenames": True}
    if image_format is not None:
        payload["imageFormat"] = image_format
    assert validate_setting_payload(
        "export_preferences",
        payload,
    ) == payload
    with pytest.raises(ValueError, match="must be boolean"):
        validate_setting_payload(
            "export_preferences",
            {"preserveOriginalFilenames": "true"},
        )


@pytest.mark.parametrize("image_format", [None, True, 1, "gif", "JPEG", {}])
def test_export_preferences_reject_invalid_image_formats(image_format) -> None:
    with pytest.raises(ValueError, match="imageFormat"):
        validate_setting_payload(
            "export_preferences",
            {"preserveOriginalFilenames": True, "imageFormat": image_format},
        )


def _current_insight_provider_payload(domain: str) -> dict[str, object]:
    common: dict[str, object] = {
        "modelName": "test-model",
        "customBaseUrl": "",
    }
    if domain in {"insight_vlm", "insight_chat"}:
        common["openaiOptions"] = {
            "request": {
                "force_json_output": False,
                "temperature": 0.3 if domain == "insight_vlm" else None,
                "extra_body": {},
            },
            "execution": {
                "use_stream": False,
                "rpm_limit": 0,
                "transport_retries": 1,
                "business_retries": 0,
            },
        }
        if domain == "insight_vlm":
            common["imageMaxSize"] = 0
        return common
    if domain == "insight_embedding":
        common["rpmLimit"] = 0
    common.update(
        {
            "transportRetries": 1,
            "businessRetries": 0,
            "timeoutSeconds": 0,
        }
    )
    return common


def _current_web_import_settings() -> dict[str, object]:
    return {
        "firecrawl": {},
        "agent": {
            "provider": "custom",
            "customBaseUrl": "https://agent.example/v1",
            "modelName": "agent-model",
            "useStream": False,
            "forceJsonOutput": True,
            "maxRetries": 3,
            "timeout": 120,
        },
        "extraction": {"prompt": "extract", "maxIterations": 10},
        "download": {
            "concurrency": 3,
            "timeout": 30,
            "retries": 3,
            "delay": 100,
            "useReferer": True,
        },
        "imagePreprocess": {
            "enabled": False,
            "autoRotate": True,
            "compression": {
                "enabled": False,
                "quality": 85,
                "maxWidth": 0,
                "maxHeight": 0,
            },
            "formatConvert": {
                "enabled": False,
                "targetFormat": "original",
            },
        },
        "advanced": {"bypassProxy": False},
        "ui": {"showAgentLogs": True, "autoImport": False},
    }


def test_web_import_settings_reject_noncurrent_field_types() -> None:
    valid = _current_web_import_settings()
    assert validate_setting_payload("web_import", valid) == valid

    invalid_boolean = deepcopy(valid)
    invalid_boolean["download"]["useReferer"] = "true"
    with pytest.raises(ValueError, match="download.useReferer must be boolean"):
        validate_setting_payload("web_import", invalid_boolean)

    invalid_string = deepcopy(valid)
    invalid_string["agent"]["modelName"] = None
    with pytest.raises(ValueError, match="agent.modelName must be a string"):
        validate_setting_payload("web_import", invalid_string)


def test_web_import_settings_have_no_arbitrary_numeric_upper_gates() -> None:
    payload = _current_web_import_settings()
    payload["agent"]["maxRetries"] = 101
    payload["agent"]["timeout"] = 3_601
    payload["extraction"]["maxIterations"] = 101
    payload["download"].update(
        {
            "concurrency": 33,
            "timeout": 3_601,
            "retries": 101,
            "delay": 60_001,
        }
    )
    payload["imagePreprocess"]["compression"].update(
        {"maxWidth": 100_001, "maxHeight": 100_001}
    )

    assert validate_setting_payload("web_import", payload) == payload


def test_web_import_timeouts_accept_fractional_seconds() -> None:
    payload = _current_web_import_settings()
    payload["agent"]["timeout"] = 120.5
    payload["download"]["timeout"] = 30.25

    assert validate_setting_payload("web_import", payload) == payload


def test_web_import_provider_setting_accepts_only_current_fields() -> None:
    valid = {
        "modelName": "agent-model",
        "customBaseUrl": "https://agent.example/v1",
    }
    assert validate_provider_setting_payload(
        "web_import_agent",
        "custom",
        valid,
    ) == valid

    with pytest.raises(ValueError, match="invalid fields"):
        validate_provider_setting_payload(
            "web_import_agent",
            "custom",
            {**valid, "openaiOptions": {}},
        )


def test_provider_settings_reject_fields_owned_by_other_domains() -> None:
    with pytest.raises(ValueError, match="unknown fields"):
        validate_provider_setting_payload(
            "translation",
            "custom",
            {"batchSize": 3},
        )


def test_ai_batch_provider_settings_have_no_fixed_upper_bound() -> None:
    assert validate_provider_setting_payload(
        "hq",
        "custom",
        {"batchSize": 128},
    ) == {"batchSize": 128}

    assert validate_provider_setting_payload(
        "proofreading_11111111-1111-4111-8111-111111111111",
        "custom",
        {"batchSize": 256},
    ) == {"batchSize": 256}


def test_credentials_require_the_current_domain_provider_identity() -> None:
    assert validate_credential_secret(
        "online_model_connection",
        "11111111-1111-4111-8111-111111111111",
        {"api_key": "secret"},
    ) == {"api_key": "secret"}
    with pytest.raises(ValueError, match="ID 无效"):
        validate_credential_secret(
            "online_model_connection",
            "not-a-connection-id",
            {"api_key": "secret"},
        )
    with pytest.raises(ValueError, match="does not support"):
        validate_credential_secret(
            "ai_vision_ocr",
            "jina",
            {"ai_vision_api_key": "secret"},
        )
    with pytest.raises(ValueError, match="unsupported credential"):
        validate_credential_secret(
            "web_import_firecrawl",
            "custom",
            {"api_key": "secret"},
        )
    with pytest.raises(ValueError, match="HTTP credential is invalid"):
        validate_credential_secret(
            "web_import_http",
            "headers",
            {"headers": {"Referer": ""}},
        )
    assert validate_credential_secret("translation", "custom", {"api_key": "   "}) == {"api_key": ""}
    with pytest.raises(ValueError, match="must be strings"):
        validate_credential_secret(
            "translation",
            "custom",
            {"api_key": 123},
        )


def test_settings_load_bound_credential_and_unbind_without_deleting_history(platform) -> None:
    _data_root, engine = platform
    repository = SettingsRepository(engine)
    initial = repository.save_transaction(
        credentials_edits=(CredentialEdit(
            domain="web_import_firecrawl", provider="firecrawl", secret={"api_key": "old-key"},
            base_revision=0, client_ref="key",
        ),),
        providers=(ProviderSettingMutation(
            domain="web_import_firecrawl", provider="firecrawl", payload={}, base_revision=0,
            credential_edit_ref="key",
        ),),
    )["credentials"][0]
    latest = repository.save_transaction(credentials_edits=(CredentialEdit(
        domain="web_import_firecrawl", provider="firecrawl", secret={"api_key": "new-key"},
        credential_id=initial["credentialId"], base_revision=initial["revision"], client_ref="key",
    ),))["credentials"][0]
    document = repository.load(domains=("web_import_firecrawl",))
    assert document["providerSettings"][0]["credentialVersionId"] == initial["credentialVersionId"]
    assert {row["credentialVersionId"] for row in document["credentials"]} == {
        initial["credentialVersionId"], latest["credentialVersionId"],
    }
    assert repository.resolve_provider_secret(domain="web_import_firecrawl", provider="firecrawl") == {"api_key": "old-key"}
    repository.save_transaction(providers=(ProviderSettingMutation(
        domain="web_import_firecrawl", provider="firecrawl", payload={}, base_revision=1,
        credential_version_id=None,
    ),))
    assert repository.load(domains=("web_import_firecrawl",))["providerSettings"][0]["credentialVersionId"] is None
    with pytest.raises(LookupError):
        repository.resolve_provider_secret(domain="web_import_firecrawl", provider="firecrawl")
    assert repository.resolve_secret(initial["credentialVersionId"]) == {"api_key": "old-key"}


@pytest.mark.parametrize(('provider', 'operation', 'role', 'unsupported_role'), [
    ('baidu_translate', 'translation', 'translation', 'insight_chat'),
    ('youdao_translate', 'translation', 'translation', 'plugin_agent'),
    ('baidu_ocr', 'ocr', 'ocr', 'ai_vision_ocr'),
])
def test_online_model_operations_preserve_protocol_limits(provider, operation, role, unsupported_role) -> None:
    from src.backend_v2.settings.online_models import allowed_operations, role_operations, runtime_provider

    assert allowed_operations(provider) == {operation}
    assert runtime_provider(provider) == ('baidu' if role == 'ocr' else provider)
    assert operation in role_operations(role)
    assert operation not in role_operations(unsupported_role)


def test_one_vision_card_serves_text_workflows(platform) -> None:
    from src.backend_v2.browser_extension.dom_agent import BrowserDomAgentProviderResolver
    from src.backend_v2.plugins.agent import PluginAgentProviderResolver
    from src.backend_v2.settings.resolver import SettingsResolver

    _root, engine = platform
    seed_system_records(engine)
    settings = SettingsRepository(engine)
    cards = []
    for index, operation in enumerate(("text", "vision"), start=1):
        cards.append({
            "id": f"00000000-0000-4000-8000-{index:012d}",
            "modelName": f"fixture-{operation}",
            "connection": {"id": str(uuid4()), "provider": "custom", "baseUrl": f"https://{operation}.example/v1"},
            "operation": operation,
            "extraBody": {},
        })
    text_card, vision_card = cards
    catalog, = settings.load(domains=("online_models",))["settings"]
    settings.save_transaction(
        settings=(SettingMutation("online_models", {"providerDefaults": {}, "models": cards}, catalog["revision"]),),
        credentials_edits=tuple(CredentialEdit(
            "online_model_connection", card["connection"]["id"], {"api_key": f"{card['operation']}-key"}, 0,
        ) for card in cards),
    )

    entries = {row["domain"]: row for row in settings.load(domains=("translation", "insight"))["settings"]}
    translation, insight = entries["translation"], entries["insight"]
    translation["payload"]["pluginAgent"]["provider"] = text_card["id"]
    saved = settings.save_transaction(settings=(SettingMutation("translation", translation["payload"], translation["revision"]),))
    for section in ("translation", "pluginAgent"):
        translation["payload"][section]["provider"] = vision_card["id"]
    insight["payload"]["chat"]["provider"] = vision_card["id"]
    settings.save_transaction(settings=(
        SettingMutation("translation", translation["payload"], saved["settings"][0]["revision"]),
        SettingMutation("insight", insight["payload"], insight["revision"]),
    ))
    SettingsRepository(engine, browser_extension=True).save_transaction(
        settings=(SettingMutation("browser_dom_agent", {"provider": vision_card["id"]}, 0),),
    )

    resolver = SettingsResolver(engine)
    frozen = (
        resolver.resolve_translation(chapter_id=QUICK_WORKSPACE_CHAPTER_ID, command={
            "mode": "standard", "executionMode": "sequential", "skipCompleted": False,
        })["translation"],
        resolver.resolve_insight(book_id=QUICK_WORKSPACE_BOOK_ID, scope="global")["chat"],
        PluginAgentProviderResolver(engine).snapshot(),
    )
    for selected in frozen:
        assert selected["model_name"] == "fixture-vision"
        assert selected["custom_base_url"] == vision_card["connection"]["baseUrl"]
        assert settings.resolve_secret(selected["credentialVersionId"]) == {"api_key": "vision-key"}
    extension = BrowserDomAgentProviderResolver(engine).runtime_config()
    assert extension["model_name"] == "fixture-vision"
    assert extension["custom_base_url"] == vision_card["connection"]["baseUrl"]
    assert extension["api_key"] == "vision-key"


def test_online_model_cards_keep_independent_credentials_and_frozen_jobs(platform) -> None:
    from uuid import uuid4

    from src.backend_v2.settings.resolver import SettingsResolver

    root, engine = platform
    seed_system_records(engine)
    app = Flask("online-models-test")
    app.register_blueprint(create_settings_blueprint(data_root=root, engine=engine, profile=LOCAL_PROFILE))
    client = app.test_client()
    repository = SettingsRepository(engine)
    resolver = SettingsResolver(engine)

    def save(key: str, **payload):
        return client.put("/api/v2/settings/transactions", json=payload, headers={"Idempotency-Key": key})

    def credential(connection, value):
        return {"domain": "online_model_connection", "provider": connection["id"], "baseRevision": 0,
                "secret": {"api_key": value}, "clientRef": connection["id"]}

    first, second, edited = [
        {"id": str(uuid4()), "provider": "openai", "baseUrl": address}
        for address in ("https://one.test/v1", "https://two.test/v1", "https://edited.test/v1")
    ]
    text_card, vision_card, tools_card, other_card = [
        {"id": str(uuid4()), "connection": connection, "modelName": "gpt-4o-mini", "operation": operation,
         "extraBody": {"service_tier": "default"}}
        for operation, connection in (("text", first), ("vision", first), ("tools", first), ("text", second))
    ]
    text_card["providerDisplayName"] = "  主网关  "
    vision_card["providerDisplayName"] = "视觉网关"
    catalog = {"providerDefaults": {"openai": second}, "models": [text_card, vision_card, tools_card, other_card]}
    result = save("create-cards", settings=[{"domain": "online_models", "baseRevision": 1, "payload": catalog}],
                  credentialEdits=[credential(first, "fixture-one"), credential(second, "fixture-two")])
    assert result.status_code == 200, result.json
    initial = result.json["credentials"][0]
    saved_catalog = repository.load(domains=("online_models",))["settings"][0]["payload"]
    assert saved_catalog["providerDefaults"] == {"openai": second}
    assert [card.get("providerDisplayName") for card in saved_catalog["models"]] == ["主网关", "视觉网关", None, None]

    entries = {row["domain"]: row for row in repository.load(domains=("translation", "web_import"))["settings"]}
    translation = entries["translation"]["payload"]
    translation.update(ocrEngine="ai_vision")
    translation["translation"]["provider"] = text_card["id"]
    translation["aiVisionOcr"]["provider"] = text_card["id"]
    assert save("reject-text-for-ocr", settings=[{
        "domain": "translation", "baseRevision": entries["translation"]["revision"], "payload": translation,
    }]).status_code == 422
    translation["aiVisionOcr"]["provider"] = vision_card["id"]
    entries["web_import"]["payload"]["agent"]["provider"] = tools_card["id"]
    result = save("bind-cards", settings=[
        {"domain": domain, "baseRevision": row["revision"], "payload": row["payload"]}
        for domain, row in entries.items()
    ])
    assert result.status_code == 200, result.json

    def freeze_translation():
        return resolver.resolve_translation(chapter_id=QUICK_WORKSPACE_CHAPTER_ID, command={
            "mode": "standard", "executionMode": "sequential", "skipCompleted": False,
        })

    frozen = freeze_translation()
    assert frozen["translation"]["provider"] == frozen["ocr"]["ai_vision_provider"] == "openai"
    assert frozen["translation"]["credentialVersionId"] == initial["credentialVersionId"]
    assert frozen["ocr"]["credentialVersionId"] == initial["credentialVersionId"]
    assert frozen["translation"]["openai_options"]["request"]["extra_body"] == text_card["extraBody"]
    agent = resolver.resolve_web_import(source_url="https://comic.invalid/chapter")["agent"]
    assert agent["credentialVersionId"] == initial["credentialVersionId"]
    assert agent["extraBody"] == tools_card["extraBody"]

    catalog["models"][0] = {**text_card, "connection": edited, "providerDisplayName": "  "}
    result = save("edit-one-card", settings=[{"domain": "online_models", "baseRevision": 2, "payload": catalog}],
                  credentialEdits=[credential(edited, "fixture-edited")])
    assert result.status_code == 200, result.json
    saved_cards = repository.load(domains=("online_models",))["settings"][0]["payload"]["models"]
    assert "providerDisplayName" not in saved_cards[0]
    assert saved_cards[1]["providerDisplayName"] == "视觉网关"
    latest = freeze_translation()
    assert repository.resolve_secret(latest["translation"]["credentialVersionId"]) == {"api_key": "fixture-edited"}
    assert repository.resolve_secret(latest["ocr"]["credentialVersionId"]) == {"api_key": "fixture-one"}
    assert repository.resolve_secret(frozen["translation"]["credentialVersionId"]) == {"api_key": "fixture-one"}
    assert latest["translation"]["custom_base_url"] == edited["baseUrl"]

    result = save("delete-first-card", settings=[
        {"domain": "online_models", "baseRevision": 3, "payload": {**catalog, "models": catalog["models"][1:]}},
    ])
    assert result.status_code == 200, result.json
    entry = repository.load(domains=("translation",))["settings"][0]
    assert result.json["modelUnbindings"] == [{"domain": "translation", "revision": entry["revision"]}]
    assert "onlineModelId" not in entry["payload"]["translation"]
    assert entry["payload"]["aiVisionOcr"]["onlineModelId"] == vision_card["id"]
    entry["payload"]["translation"]["provider"] = other_card["id"]
    result = save("select-other-key", settings=[{
        "domain": "translation", "baseRevision": entry["revision"], "payload": entry["payload"],
    }])
    assert result.status_code == 200, result.json
    latest = freeze_translation()
    assert repository.resolve_secret(latest["translation"]["credentialVersionId"]) == {"api_key": "fixture-two"}
    assert SettingsRepository(engine).load(domains=("translation",))["settings"][0]["payload"]["translation"]["onlineModelId"] == other_card["id"]


@pytest.mark.parametrize("domain,provider,initial_secret,empty_secret", [
    ("web_import_firecrawl", "firecrawl", {"api_key": "old-key"}, {"api_key": ""}),
    ("web_import_http", "headers", {"cookie": "old-cookie", "headers": {"X-Test": "test"}}, {"cookie": ""}),
])
def test_settings_store_and_load_empty_credential_fields(platform, domain, provider, initial_secret, empty_secret) -> None:
    _data_root, engine = platform
    repository = SettingsRepository(engine)
    payload = {}
    initial = repository.save_transaction(
        credentials_edits=(CredentialEdit(domain=domain, provider=provider, secret=initial_secret,
                                         base_revision=0, client_ref="key"),),
        providers=(ProviderSettingMutation(domain=domain, provider=provider, payload=payload,
                                          base_revision=0, credential_edit_ref="key"),),
    )["credentials"][0]
    saved = repository.save_transaction(
        credentials_edits=(CredentialEdit(domain=domain, provider=provider, secret=empty_secret,
                                         credential_id=initial["credentialId"], base_revision=1, client_ref="key"),),
        providers=(ProviderSettingMutation(domain=domain, provider=provider, payload=payload,
                                          base_revision=1, credential_edit_ref="key"),),
    )["credentials"][0]
    assert saved["secret"] == empty_secret
    assert saved["hasKey"] is any(empty_secret.values())
    assert repository.load(domains=(domain,))["credentials"][0]["secret"] == empty_secret
    assert repository.resolve_provider_secret(domain=domain, provider=provider) == empty_secret


@pytest.mark.parametrize(
    ("domain", "provider", "field", "value"),
    [
        ("insight_embedding", "openai", "rpmLimit", -1),
        ("insight_embedding", "openai", "rpmLimit", 1.5),
        ("insight_embedding", "openai", "transportRetries", -1),
        ("insight_vlm", "gemini", "imageMaxSize", -1),
        ("insight_image_gen", "gpt2api", "timeoutSeconds", -0.5),
    ],
)
def test_provider_numeric_settings_reject_invalid_values(
    domain: str,
    provider: str,
    field: str,
    value: float,
) -> None:
    payload = _current_insight_provider_payload(domain)
    payload[field] = value
    with pytest.raises(ValueError, match=field):
        validate_provider_setting_payload(
            domain,
            provider,
            payload,
        )


def test_provider_timeouts_accept_fractional_seconds() -> None:
    for domain, provider in (
        ("insight_embedding", "openai"),
        ("insight_reranker", "qwen"),
        ("insight_image_gen", "gpt2api"),
    ):
        payload = _current_insight_provider_payload(domain)
        payload["timeoutSeconds"] = 12.5
        assert validate_provider_setting_payload(
            domain,
            provider,
            payload,
        ) == payload


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("auxYoloConfThreshold", 1.01, "must be from 0 to 1"),
        ("auxYoloOverlapThreshold", -0.01, "must be from 0 to 1"),
        (
            "saberYoloRefineOverlapThreshold",
            101,
            "must be from 0 to 100",
        ),
    ],
)
def test_translation_detection_thresholds_use_one_current_unit(
    field: str,
    value: float,
    message: str,
) -> None:
    payload = default_translation_settings()
    payload[field] = value

    with pytest.raises(ValueError, match=message):
        validate_setting_payload("translation", payload)


def test_translation_detection_percentages_accept_decimal_values() -> None:
    payload = default_translation_settings()
    payload["minTextBlockAreaPercent"] = 0.125
    payload["auxYoloConfThreshold"] = 0.45
    payload["auxYoloOverlapThreshold"] = 0.15
    payload["saberYoloRefineOverlapThreshold"] = 47.5
    payload["hybridOcr"]["confidenceThreshold"] = 0.35
    payload["boxExpand"] = {
        "ratio": 7.5,
        "top": 1.25,
        "bottom": 2.5,
        "left": 3.75,
        "right": 4.5,
    }
    payload["preciseMask"]["boxExpandRatio"] = 12.5

    assert validate_setting_payload(
        "translation",
        payload,
    ) == payload


def test_ai_line_breaks_are_opt_in_for_existing_translation_settings() -> None:
    payload = default_translation_settings()
    assert payload.pop("aiLineBreaks") is False
    assert validate_setting_payload("translation", payload)["aiLineBreaks"] is False
    payload["aiLineBreaks"] = "false"
    with pytest.raises(ValueError, match="aiLineBreaks"):
        validate_setting_payload("translation", payload)


def test_translation_settings_validate_paddleocr_vl_prompt_language() -> None:
    payload = default_translation_settings()
    assert payload["paddleOcrVl"] == {"sourceLanguage": "japanese"}

    payload["paddleOcrVl"]["sourceLanguage"] = "unsupported"
    with pytest.raises(ValueError, match="paddleOcrVl.sourceLanguage"):
        validate_setting_payload("translation", payload)


def test_factory_translation_defaults_match_algorithm_prompt_protocols() -> None:
    payload = default_translation_settings()
    translation = payload["translation"]

    assert translation["batchNormalPrompt"] == (
        shared_constants.BATCH_TRANSLATE_SYSTEM_TEMPLATE
    )
    assert translation["batchJsonPrompt"] == (
        shared_constants.BATCH_TRANSLATE_JSON_SYSTEM_TEMPLATE
    )
    assert translation["singleNormalPrompt"] == shared_constants.DEFAULT_PROMPT
    assert translation["singleJsonPrompt"] == (
        shared_constants.DEFAULT_TRANSLATE_JSON_PROMPT
    )
    assert payload["aiVisionOcr"]["prompt"] == (
        shared_constants.DEFAULT_AI_VISION_OCR_PROMPT
    )
    assert payload["hqTranslation"]["prompt"] == (
        shared_constants.DEFAULT_HQ_TRANSLATE_PROMPT
    )


def test_translation_settings_reject_nullable_browser_temperature() -> None:
    payload = default_translation_settings()
    payload["translation"]["openaiOptions"]["request"]["temperature"] = None

    with pytest.raises(ValueError, match="temperature must be from 0 to 2"):
        validate_setting_payload("translation", payload)


@pytest.mark.parametrize(('requested', 'expected'), [(1, 1), (4, 4), (8, 4)])
def test_parallel_deep_learning_concurrency_is_bounded_by_four_pools(requested, expected) -> None:
    payload = default_translation_settings()
    payload["parallel"]["deepLearningLockSize"] = requested

    validated = validate_setting_payload("translation", payload)

    assert validated["parallel"]["deepLearningLockSize"] == expected
    assert payload["parallel"]["deepLearningLockSize"] == requested


def test_old_parallel_setting_loads_without_resetting_other_fields(platform) -> None:
    _root, engine = platform
    repository = SettingsRepository(engine)
    payload = default_translation_settings()
    payload["targetLanguage"] = "zh"
    repository.save_transaction(settings=(SettingMutation("translation", payload, 0),))
    with engine.begin() as connection:
        stored = json.loads(connection.execute(select(app_settings.c.payload_json).where(app_settings.c.domain == "translation")).scalar_one())
        stored["parallel"] = {"enabled": True, "deepLearningLockSize": 8}
        connection.execute(update(app_settings).where(app_settings.c.domain == "translation").values(payload_json=json.dumps(stored)))
    loaded = repository.load(domains=("translation",))["settings"][0]
    assert loaded["payload"]["parallel"]["deepLearningLockSize"] == 4
    assert loaded["payload"]["parallel"]["maxActiveStages"] == 0
    assert set(loaded["payload"]["parallel"]["stageConcurrency"].values()) == {1}
    assert loaded["payload"]["targetLanguage"] == "zh"
    repository.save_transaction(settings=(SettingMutation("translation", loaded["payload"], loaded["revision"]),))
    with engine.connect() as connection:
        saved = json.loads(connection.execute(select(app_settings.c.payload_json).where(app_settings.c.domain == "translation")).scalar_one())
    assert saved["parallel"]["deepLearningLockSize"] == 4


@pytest.mark.parametrize("limits, invalid_field", [
    ({"maxActiveStages": -1}, "maxActiveStages"),
    ({"stageConcurrency": {"translate": 0}}, "stageConcurrency.translate"),
    ({"stageConcurrency": {"ocr": True}}, "stageConcurrency.ocr"),
    ({"stageConcurrency": {"export": 2}}, "unknown parallel stage"),
])
def test_translation_settings_reject_invalid_parallel_stage_limits(limits, invalid_field) -> None:
    payload = default_translation_settings()
    payload["parallel"].update(limits)
    with pytest.raises(ValueError, match=invalid_field):
        validate_setting_payload("translation", payload)


def test_ai_translation_batch_sizes_have_no_fixed_upper_bound() -> None:
    payload = default_translation_settings()
    payload["hqTranslation"]["batchSize"] = 128
    payload["proofreading"]["rounds"] = [
        {
            **payload["hqTranslation"],
            "id": "11111111-1111-4111-8111-111111111111",
            "name": "第1轮",
            "batchSize": 256,
        }
    ]

    validated = validate_setting_payload("translation", payload)

    assert validated["hqTranslation"]["batchSize"] == 128
    assert validated["proofreading"]["rounds"][0]["batchSize"] == 256


def test_translation_settings_require_unique_proofreading_round_ids() -> None:
    payload = default_translation_settings()
    round_id = "11111111-1111-4111-8111-111111111111"
    payload["proofreading"]["rounds"] = [
        {**payload["hqTranslation"], "id": round_id, "name": "第1轮"},
        {**payload["hqTranslation"], "id": round_id, "name": "第2轮"},
    ]

    with pytest.raises(ValueError, match="unique IDs"):
        validate_setting_payload("translation", payload)


def test_translation_settings_drop_the_unused_global_proofreading_retry() -> None:
    payload = default_translation_settings()

    assert set(payload["proofreading"]) == {"enabled", "rounds"}

    retired = deepcopy(payload)
    retired["proofreading"]["maxRetries"] = 2
    with pytest.raises(ValueError, match="invalid fields"):
        validate_setting_payload("translation", retired)



def test_removing_middle_proofreading_round_prunes_only_current_provider_setting(
    platform,
) -> None:
    _data_root, engine = platform
    repository = SettingsRepository(engine)
    round_ids = (
        "11111111-1111-4111-8111-111111111111",
        "22222222-2222-4222-8222-222222222222",
        "33333333-3333-4333-8333-333333333333",
    )
    domains = tuple(f"proofreading_{round_id}" for round_id in round_ids)
    cards = [add_model_card(repository, "openai", f"proof-model-{index}", "vision", api_key=f"secret-{index}")
             for index in range(1, 4)]
    payload = default_translation_settings()
    payload["proofreading"] = {
        "enabled": True,
        "rounds": [
            {
                **payload["hqTranslation"],
                "id": round_id,
                "name": f"第{index + 1}轮",
                "provider": cards[index],
            }
            for index, round_id in enumerate(round_ids)
        ],
    }
    repository.save_transaction(
        settings=(SettingMutation("translation", payload, 0),),
    )
    stale_credential = next(
        row for row in repository.load()["providerSettings"]
        if row["domain"] == domains[1]
    )

    updated = deepcopy(payload)
    updated["proofreading"]["rounds"].pop(1)
    updated["proofreading"]["rounds"][0]["provider"] = cards[1]
    repository.save_transaction(
        settings=(SettingMutation("translation", updated, 1),),
    )

    loaded = repository.load()
    assert {
        row["domain"]
        for row in loaded["providerSettings"]
        if str(row["domain"]).startswith("proofreading_")
    } == {domains[0], domains[2]}
    assert {row["payload"]["onlineModelId"] for row in loaded["providerSettings"]
            if row["domain"] == domains[0]} == {cards[0], cards[1]}
    assert len(loaded["credentials"]) == len(cards)
    assert repository.resolve_secret(
        str(stale_credential["credentialVersionId"])
    ) == {"api_key": "secret-2"}


def test_settings_load_uses_one_consistent_read_snapshot(platform) -> None:
    data_root, engine = platform
    repository = SettingsRepository(engine)
    card = add_model_card(repository, "openai", "old-model", "text")
    payload = default_translation_settings()
    payload["translation"]["provider"] = card
    repository.save_transaction(
        settings=(
            SettingMutation(
                domain="translation",
                payload=payload,
                base_revision=0,
            ),
        ),
    )
    updated_payload = deepcopy(payload)
    updated_payload["targetLanguage"] = "en"
    updated_catalog = repository.load(domains=("online_models",))["settings"][0]["payload"]
    updated_catalog["models"][0]["modelName"] = "new-model"
    triggered = False

    def update_between_reads(
        _connection,
        _cursor,
        statement: str,
        _parameters,
        _context,
        _executemany: bool,
    ) -> None:
        nonlocal triggered
        if triggered or "FROM app_settings" not in statement:
            return
        triggered = True
        with sqlite3.connect(data_root / "saber.sqlite3", timeout=5) as writer:
            writer.execute("PRAGMA busy_timeout=5000")
            writer.execute(
                "UPDATE app_settings SET revision = 2, payload_json = ? "
                "WHERE domain = 'translation'",
                (json.dumps(setting_storage_payload("translation", updated_payload), separators=(",", ":")),),
            )
            writer.execute(
                "UPDATE app_settings SET revision = 2, payload_json = ? WHERE domain = 'online_models'",
                (json.dumps(updated_catalog),),
            )

    event.listen(engine, "after_cursor_execute", update_between_reads)
    try:
        loaded = repository.load(domains=("translation",))
    finally:
        event.remove(engine, "after_cursor_execute", update_between_reads)

    assert triggered is True
    assert loaded["settings"][0]["revision"] == 1
    assert loaded["settings"][0]["payload"]["targetLanguage"] == "zh"
    assert loaded["providerSettings"][0]["revision"] == 1
    assert loaded["providerSettings"][0]["payload"]["modelName"] == "old-model"


def test_second_launcher_is_rejected_for_the_same_data_root(tmp_path: Path) -> None:
    data_root = tmp_path / "data-v2"
    (data_root / "runtime").mkdir(parents=True)
    first = DataRootLock(data_root)
    second = DataRootLock(data_root)
    first.acquire()
    try:
        with pytest.raises(DataRootAlreadyLocked):
            second.acquire()
    finally:
        first.release()

    second.acquire()
    second.release()


def test_process_epoch_registration_allows_unbound_pid_and_rejects_negative(
    platform,
) -> None:
    _data_root, engine = platform
    repository = ProcessEpochRepository(engine)
    registration = EpochRegistration("unbound-api", "token", "api", 0)

    repository.register(registration)

    with engine.connect() as connection:
        assert connection.execute(
            select(process_epochs.c.pid).where(process_epochs.c.id == "unbound-api")
        ).scalar_one() == 0
    with pytest.raises(ValueError, match="non-negative"):
        repository.register(EpochRegistration("invalid-api", "token", "api", -1))


def test_worker_recovery_is_idempotent_and_preserves_chapter_lock(platform) -> None:
    _data_root, engine = platform
    seed_system_records(engine)
    repository = ProcessEpochRepository(engine)
    registration = EpochRegistration("worker-epoch", "worker-token", "worker", 123)
    repository.register(registration)
    with engine.begin() as connection:
        connection.execute(
            insert(books).values(id="book", kind="library", title="Book")
        )
        connection.execute(
            insert(chapters).values(
                id="chapter",
                book_id="book",
                ordinal=1,
                title="Chapter",
            )
        )
        connection.execute(
            insert(jobs).values(
                id="job",
                kind="translation",
                status="running",
                chapter_id="chapter",
                config_json="{}",
                latest_progress_json=_stored_job_progress("running"),
                worker_epoch_id=registration.epoch_id,
                attempt_id="attempt",
            )
        )
        connection.execute(
            insert(chapter_write_locks).values(
                chapter_id="chapter",
                job_id="job",
            )
        )

    first = repository.reconcile_dead_worker(registration.epoch_id)
    second = repository.reconcile_dead_worker(registration.epoch_id)
    assert first.changed and first.jobs_interrupted == 1
    assert not second.changed
    with engine.connect() as connection:
        job = connection.execute(
            select(
                jobs.c.status,
                jobs.c.attempt_id,
                jobs.c.latest_progress_json,
            ).where(jobs.c.id == "job")
        ).one()
        lock_count = connection.execute(
            select(text("COUNT(*)")).select_from(chapter_write_locks)
        ).scalar_one()
    assert job[:2] == ("interrupted", None)
    assert json.loads(job.latest_progress_json)["jobStatus"] == "interrupted"
    assert lock_count == 1


def test_normal_worker_close_interrupts_running_jobs(platform) -> None:
    _data_root, engine = platform
    seed_system_records(engine)
    repository = ProcessEpochRepository(engine)
    registration = EpochRegistration(
        "worker-normal-close",
        "worker-normal-token",
        "worker",
        321,
    )
    repository.register(registration)
    with engine.begin() as connection:
        connection.execute(
            insert(jobs).values(
                id="normal-close-job",
                kind="export",
                status="running",
                config_json="{}",
                latest_progress_json=_stored_job_progress("running"),
                worker_epoch_id=registration.epoch_id,
                attempt_id="normal-close-attempt",
            )
        )

    assert repository.close(registration)
    assert not repository.close(registration)
    with engine.connect() as connection:
        assert connection.execute(
            select(jobs.c.status).where(jobs.c.id == "normal-close-job")
        ).scalar_one() == "interrupted"
        assert connection.execute(
            select(process_epochs.c.status).where(
                process_epochs.c.id == registration.epoch_id
            )
        ).scalar_one() == "closed"


def test_startup_reconciles_work_left_by_an_already_closed_epoch(platform) -> None:
    _data_root, engine = platform
    seed_system_records(engine)
    repository = ProcessEpochRepository(engine)
    registration = EpochRegistration(
        "closed-worker",
        "closed-worker-token",
        "worker",
        654,
    )
    repository.register(registration)
    with engine.begin() as connection:
        connection.execute(
            update(process_epochs)
            .where(process_epochs.c.id == registration.epoch_id)
            .values(status="closed")
        )
        connection.execute(
            insert(jobs).values(
                id="closed-epoch-orphan-job",
                kind="export",
                status="running",
                config_json="{}",
                latest_progress_json=_stored_job_progress("running"),
                worker_epoch_id=registration.epoch_id,
                attempt_id="closed-epoch-orphan-attempt",
            )
        )

    results = repository.reconcile_orphaned_work()

    assert len(results) == 1
    assert results[0].jobs_interrupted == 1
    with engine.connect() as connection:
        assert connection.execute(
            select(jobs.c.status).where(jobs.c.id == "closed-epoch-orphan-job")
        ).scalar_one() == "interrupted"


def test_startup_interrupts_running_job_without_a_worker_epoch(platform) -> None:
    _data_root, engine = platform
    seed_system_records(engine)
    repository = ProcessEpochRepository(engine)
    with engine.begin() as connection:
        connection.execute(
            insert(jobs).values(
                id="missing-epoch-job",
                kind="export",
                status="running",
                config_json="{}",
                latest_progress_json=_stored_job_progress("running"),
                worker_epoch_id=None,
                attempt_id="missing-epoch-attempt",
            )
        )

    results = repository.reconcile_orphaned_work()

    assert len(results) == 1
    assert results[0].epoch_id == "missing"
    assert results[0].jobs_interrupted == 1
    with engine.connect() as connection:
        assert connection.execute(
            select(jobs.c.status).where(jobs.c.id == "missing-epoch-job")
        ).scalar_one() == "interrupted"


def test_startup_recovers_all_running_work_without_an_executor_epoch(platform) -> None:
    _data_root, engine = platform
    seed_system_records(engine)
    repository = ProcessEpochRepository(engine)
    with engine.begin() as connection:
        connection.execute(
            insert(books).values(id="orphan-book", kind="library", title="Book")
        )
        connection.execute(
            insert(chapters).values(
                id="orphan-chapter",
                book_id="orphan-book",
                ordinal=1,
                title="Chapter",
            )
        )
        for ordinal, page_id in enumerate(
            ("worker-page", "safe-api-page", "remote-page", "render-page"),
            start=1,
        ):
            connection.execute(
                insert(pages).values(
                    id=page_id,
                    chapter_id="orphan-chapter",
                    ordinal=ordinal,
                    logical_source_path=f"{page_id}.png",
                    render_status=("rendering" if page_id == "render-page" else "not_rendered"),
                )
            )
        connection.execute(
            insert(bubbles).values(
                id="remote-bubble",
                page_id="remote-page",
                ordinal=1,
                payload_json="{}",
                updated_revision=1,
            )
        )
        connection.execute(
            insert(operations),
            [
                {
                    "id": "missing-worker-operation",
                    "kind": "page_detect",
                    "executor_role": "worker",
                    "status": "running",
                    "page_id": "worker-page",
                    "bubble_id": None,
                    "base_revision": 1,
                    "request_json": "{}",
                    "executor_epoch_id": None,
                    "attempt_id": "worker-attempt",
                },
                {
                    "id": "missing-safe-api-operation",
                    "kind": "page_repair",
                    "executor_role": "api",
                    "status": "running",
                    "page_id": "safe-api-page",
                    "bubble_id": None,
                    "base_revision": 1,
                    "request_json": "{}",
                    "executor_epoch_id": None,
                    "attempt_id": "safe-api-attempt",
                },
                {
                    "id": "missing-remote-operation",
                    "kind": "bubble_translate",
                    "executor_role": "api",
                    "status": "running",
                    "page_id": "remote-page",
                    "bubble_id": "remote-bubble",
                    "base_revision": 1,
                    "request_json": "{}",
                    "executor_epoch_id": None,
                    "attempt_id": "remote-attempt",
                },
            ],
        )
        connection.execute(
            insert(render_requests).values(
                id="missing-render",
                page_id="render-page",
                requested_revision=1,
                rendering_revision=1,
                status="running",
                executor_epoch_id=None,
                attempt_id="render-attempt",
            )
        )
        connection.execute(
            insert(transient_requests),
            [
                {
                    "id": "missing-open-transient",
                    "kind": "vector_query",
                    "status": "running",
                    "connection_token_hash": "open-token",
                    "connection_open": True,
                    "request_json": "{}",
                    "worker_epoch_id": None,
                    "attempt_id": "open-attempt",
                },
                {
                    "id": "missing-closed-transient",
                    "kind": "vector_query",
                    "status": "running",
                    "connection_token_hash": "closed-token",
                    "connection_open": False,
                    "request_json": "{}",
                    "worker_epoch_id": None,
                    "attempt_id": "closed-attempt",
                },
            ],
        )

    results = repository.reconcile_orphaned_work()

    assert {(result.role, result.epoch_id) for result in results} == {
        ("worker", "missing"),
        ("api", "missing"),
    }
    with engine.connect() as connection:
        operation_statuses = {
            str(operation_id): str(status)
            for operation_id, status in connection.execute(
                select(operations.c.id, operations.c.status)
            )
        }
        render = connection.execute(
            select(
                render_requests.c.status,
                render_requests.c.rendering_revision,
            ).where(render_requests.c.id == "missing-render")
        ).one()
        transient_statuses = {
            str(request_id): str(status)
            for request_id, status in connection.execute(
                select(transient_requests.c.id, transient_requests.c.status)
            )
        }
        page_render_status = connection.execute(
            select(pages.c.render_status).where(pages.c.id == "render-page")
        ).scalar_one()
    assert operation_statuses == {
        "missing-worker-operation": "pending",
        "missing-safe-api-operation": "pending",
        "missing-remote-operation": "failed",
    }
    assert render == ("pending", None)
    assert transient_statuses == {
        "missing-open-transient": "pending",
        "missing-closed-transient": "cancelled",
    }
    assert page_render_status == "stale"


def test_worker_recovery_requeues_operation_with_a_durable_event(platform) -> None:
    _data_root, engine = platform
    repository = ProcessEpochRepository(engine)
    registration = EpochRegistration(
        "worker-operation-epoch",
        "worker-operation-token",
        "worker",
        654,
    )
    repository.register(registration)
    with engine.begin() as connection:
        connection.execute(
            insert(books).values(id="book", kind="library", title="Book")
        )
        connection.execute(
            insert(chapters).values(
                id="chapter", book_id="book", ordinal=1, title="Chapter"
            )
        )
        connection.execute(
            insert(pages).values(
                id="page",
                chapter_id="chapter",
                ordinal=1,
                logical_source_path="page.png",
            )
        )
        connection.execute(
            insert(operations).values(
                id="worker-operation",
                kind="page_detect",
                executor_role="worker",
                status="running",
                page_id="page",
                base_revision=1,
                request_json="{}",
                executor_epoch_id=registration.epoch_id,
                attempt_id="attempt",
            )
        )

    result = repository.reconcile_dead_worker(registration.epoch_id)

    assert result.operations_requeued == 1
    with engine.connect() as connection:
        operation_status = connection.execute(
            select(operations.c.status).where(
                operations.c.id == "worker-operation"
            )
        ).scalar_one()
        event = connection.execute(
            select(operation_events.c.type, operation_events.c.payload_json).where(
                operation_events.c.operation_id == "worker-operation"
            )
        ).one()
    assert operation_status == "pending"
    assert event.type == "operation_requeued"
    assert json.loads(event.payload_json) == {"reason": "WORKER_EPOCH_LOST"}


def test_api_recovery_fails_remote_work_and_requeues_safe_render(platform) -> None:
    _data_root, engine = platform
    repository = ProcessEpochRepository(engine)
    registration = EpochRegistration("api-epoch", "api-token", "api", 321)
    repository.register(registration)
    with engine.begin() as connection:
        connection.execute(
            insert(books).values(id="book", kind="library", title="Book")
        )
        connection.execute(
            insert(chapters).values(
                id="chapter", book_id="book", ordinal=1, title="Chapter"
            )
        )
        connection.execute(
            insert(pages).values(
                id="page",
                chapter_id="chapter",
                ordinal=1,
                logical_source_path="page.png",
                render_status="rendering",
            )
        )
        connection.execute(
            insert(pages).values(
                id="repair-page",
                chapter_id="chapter",
                ordinal=2,
                logical_source_path="repair-page.png",
            )
        )
        connection.execute(
            insert(bubbles).values(
                id="bubble",
                page_id="page",
                ordinal=1,
                payload_json="{}",
                updated_revision=1,
            )
        )
        connection.execute(
            insert(operations).values(
                id="operation",
                kind="bubble_translate",
                executor_role="api",
                status="running",
                page_id="page",
                bubble_id="bubble",
                base_revision=1,
                request_json="{}",
                executor_epoch_id=registration.epoch_id,
                attempt_id="attempt",
            )
        )
        connection.execute(
            insert(render_requests).values(
                id="render",
                page_id="page",
                requested_revision=1,
                rendering_revision=1,
                status="running",
                executor_epoch_id=registration.epoch_id,
                attempt_id="render-attempt",
            )
        )
        connection.execute(
            insert(operations).values(
                id="safe-operation",
                kind="page_repair",
                executor_role="api",
                status="running",
                page_id="repair-page",
                base_revision=1,
                request_json="{}",
                executor_epoch_id=registration.epoch_id,
                attempt_id="safe-attempt",
            )
        )

    result = repository.reconcile_dead_api(registration.epoch_id)
    assert result.operations_failed == 1
    assert result.operations_requeued == 1
    assert result.renders_requeued == 1
    with engine.connect() as connection:
        operation = connection.execute(
            select(operations.c.status, operations.c.error_json).where(
                operations.c.id == "operation"
            )
        ).one()
        render = connection.execute(
            select(render_requests.c.status, render_requests.c.rendering_revision).where(
                render_requests.c.id == "render"
            )
        ).one()
        page_render_status = connection.execute(
            select(pages.c.render_status).where(pages.c.id == "page")
        ).scalar_one()
        safe_operation_status = connection.execute(
            select(operations.c.status).where(
                operations.c.id == "safe-operation"
            )
        ).scalar_one()
        events = {
            str(row.operation_id): (
                str(row.type),
                json.loads(str(row.payload_json)),
            )
            for row in connection.execute(
                select(
                    operation_events.c.operation_id,
                    operation_events.c.type,
                    operation_events.c.payload_json,
                ).where(
                    operation_events.c.operation_id.in_(
                        ("operation", "safe-operation")
                    )
                )
            )
        }
    assert operation.status == "failed"
    assert json.loads(operation.error_json)["code"] == "API_EXECUTOR_LOST"
    assert render == ("pending", None)
    assert page_render_status == "stale"
    assert safe_operation_status == "pending"
    assert events["operation"][0] == "operation_failed"
    assert events["operation"][1]["error"]["code"] == "API_EXECUTOR_LOST"
    assert events["safe-operation"] == (
        "operation_requeued",
        {"reason": "API_EPOCH_LOST"},
    )


@pytest.mark.parametrize("role", ["api", "worker"])
@pytest.mark.parametrize("end_state", ["closed", "lost"])
def test_process_identity_lasts_until_launcher_ends_it(platform, role, end_state) -> None:
    _data_root, engine = platform
    repository = ProcessEpochRepository(engine)
    registration = EpochRegistration("process", "secret", role, 123)
    repository.register(registration)
    expired_at = utcnow() - timedelta(days=365)
    with engine.begin() as connection:
        connection.execute(
            update(process_epochs)
            .where(process_epochs.c.id == registration.epoch_id)
            .values(heartbeat_at=expired_at, lease_expires_at=expired_at)
        )
    assert repository.is_active_epoch(role=role, epoch_id=registration.epoch_id)
    assert repository.validate(role=role, epoch_id=registration.epoch_id, token="secret")
    assert not repository.validate(role=role, epoch_id=registration.epoch_id, token="wrong")
    other_role = "worker" if role == "api" else "api"
    assert not repository.validate(role=other_role, epoch_id=registration.epoch_id, token="secret")
    if end_state == "closed":
        assert repository.close(registration)
    elif role == "worker":
        repository.reconcile_dead_worker(registration.epoch_id)
    else:
        repository.reconcile_dead_api(registration.epoch_id)
    assert not repository.is_active_epoch(role=role, epoch_id=registration.epoch_id)
    assert not repository.validate(role=role, epoch_id=registration.epoch_id, token="secret")
    assert not repository.bind_pid(registration, 456)


def test_launcher_epoch_tokens_are_never_persisted_in_plaintext(platform) -> None:
    _data_root, engine = platform
    repository = ProcessEpochRepository(engine)
    registrations = (
        EpochRegistration("worker-secret-epoch", "worker-secret", "worker", 123),
        EpochRegistration("api-secret-epoch", "api-secret", "api", 321),
    )
    for registration in registrations:
        repository.register(registration)

    with engine.connect() as connection:
        epoch_tokens = {
            str(row.id): str(row.token_hash)
            for row in connection.execute(
                select(process_epochs.c.id, process_epochs.c.token_hash).where(
                    process_epochs.c.id.in_(
                        registration.epoch_id for registration in registrations
                    )
                )
            )
        }

    assert epoch_tokens == {
        "worker-secret-epoch": hash_epoch_token("worker-secret"),
        "api-secret-epoch": hash_epoch_token("api-secret"),
    }
    assert repository.validate(
        role="worker",
        epoch_id="worker-secret-epoch",
        token="worker-secret",
    )
    assert repository.validate(
        role="api",
        epoch_id="api-secret-epoch",
        token="api-secret",
    )


@pytest.mark.parametrize(
    "crash_point,committed",
    [
        ("staging_fsynced", False),
        ("journal_staged", False),
        ("file_published", False),
        ("journal_file_published", False),
        ("database_before_commit", False),
        ("database_committed", True),
    ],
)
def test_asset_publication_failure_windows_are_recoverable(
    platform,
    crash_point: str,
    committed: bool,
) -> None:
    data_root, engine = platform
    storage = AssetStorageService(data_root, engine)

    def crash(point: str) -> None:
        if point == crash_point:
            raise RuntimeError(f"injected crash at {point}")

    with pytest.raises(RuntimeError, match=crash_point):
        storage.publish_bytes(
            f"payload-{crash_point}".encode(),
            extension="bin",
            mime_type="application/octet-stream",
            failpoint=crash,
        )

    storage.recover_journal(orphan_grace_seconds=0)
    with engine.connect() as connection:
        stored_assets = list(
            connection.execute(select(assets)).mappings()
        )
        assert connection.execute(select(object_commit_journal)).all() == []
    assert len(stored_assets) == int(committed)
    assert not list((data_root / "temp" / "staging").glob("*.part"))
    object_files = [
        path
        for path in (data_root / "objects").rglob("*")
        if path.is_file()
    ]
    assert len(object_files) == int(committed)
    if committed:
        stored_path = storage.resolve_relative_path(
            str(stored_assets[0]["relative_path"])
        )
        assert stored_path.read_bytes() == (
            f"payload-{crash_point}".encode()
        )


def test_public_asset_quota_stops_stream_before_spooling_the_full_upload(
    platform,
    monkeypatch,
) -> None:
    data_root, engine = platform
    seed_system_records(engine, profile_name="public")
    with engine.begin() as connection:
        connection.execute(
            update(platform_config)
            .where(platform_config.c.singleton_id == 1)
            .values(asset_quota_bytes=1024)
        )
    monkeypatch.setenv(PROFILE_ENV, "public")
    storage = AssetStorageService(data_root, engine)
    source = BytesIO(b"x" * (3 * 1024 * 1024))

    with pytest.raises(AssetQuotaExceeded) as raised:
        storage.publish_stream(
            source,
            extension="bin",
            mime_type="application/octet-stream",
        )

    assert raised.value.quota_bytes == 1024
    assert source.tell() == 1024 * 1024
    assert not list((data_root / "temp" / "staging").glob("*.part"))
    with engine.connect() as connection:
        assert connection.execute(select(assets.c.id)).all() == []
        assert connection.execute(select(object_commit_journal.c.asset_id)).all() == []


@pytest.mark.parametrize(
    ("width", "height", "message"),
    [
        (1, None, "provided together"),
        (None, 1, "provided together"),
        (0, 1, "must be positive"),
        (1, 0, "must be positive"),
    ],
)
def test_asset_publication_rejects_incomplete_or_invalid_dimensions(
    platform,
    width: int | None,
    height: int | None,
    message: str,
) -> None:
    data_root, engine = platform
    storage = AssetStorageService(data_root, engine)

    with pytest.raises(ValueError, match=message):
        storage.publish_bytes(
            b"payload",
            extension="png",
            mime_type="image/png",
            width=width,
            height=height,
        )


def test_integrity_scan_and_two_pass_gc_never_delete_referenced_assets(
    platform,
) -> None:
    data_root, engine = platform
    storage = AssetStorageService(data_root, engine)
    unreferenced = storage.publish_bytes(
        b"unused", extension="bin", mime_type="application/octet-stream"
    )
    referenced = storage.publish_bytes(
        b"font", extension="ttf", mime_type="font/ttf"
    )
    seed_system_records(engine)
    with engine.begin() as connection:
        connection.execute(insert(pages).values(id="gc-page", chapter_id=QUICK_WORKSPACE_CHAPTER_ID, ordinal=1, logical_source_path="gc.png"))
        connection.execute(insert(page_assets).values(page_id="gc-page", role="source", asset_id=referenced.id))
    storage.resolve_relative_path(referenced.relative_path).unlink()
    scan = storage.scan_integrity()
    assert scan.missing == 1

    first = storage.collect_garbage(grace_seconds=10, now=utcnow())
    second = storage.collect_garbage(
        grace_seconds=10,
        now=utcnow() + timedelta(seconds=11),
    )
    assert first.marked == 1
    assert second.deleted_rows == 1
    with engine.connect() as connection:
        remaining = set(connection.execute(select(assets.c.id)).scalars())
    assert unreferenced.id not in remaining
    assert referenced.id in remaining


def test_asset_gc_limits_each_mark_and_delete_batch(platform) -> None:
    data_root, engine = platform
    storage = AssetStorageService(data_root, engine)
    asset_ids = {
        storage.publish_bytes(
            f"unused-{index}".encode(),
            extension="bin",
            mime_type="application/octet-stream",
        ).id
        for index in range(3)
    }
    started_at = utcnow()

    first = storage.collect_garbage(
        grace_seconds=10,
        now=started_at,
        batch_limit=2,
    )
    second = storage.collect_garbage(
        grace_seconds=10,
        now=started_at,
        batch_limit=2,
    )
    third = storage.collect_garbage(
        grace_seconds=10,
        now=started_at + timedelta(seconds=11),
        batch_limit=2,
    )
    fourth = storage.collect_garbage(
        grace_seconds=10,
        now=started_at + timedelta(seconds=11),
        batch_limit=2,
    )

    assert first.marked == 2
    assert second.marked == 1
    assert third.deleted_rows == 2
    assert fourth.deleted_rows == 1
    with engine.connect() as connection:
        remaining = set(
            connection.execute(
                select(assets.c.id).where(assets.c.id.in_(asset_ids))
            ).scalars()
        )
    assert remaining == set()


def test_asset_gc_does_not_request_a_write_lock_when_nothing_can_change(
    platform,
) -> None:
    data_root, engine = platform
    storage = AssetStorageService(data_root, engine)
    referenced = storage.publish_bytes(
        b"font",
        extension="ttf",
        mime_type="font/ttf",
    )
    seed_system_records(engine)
    with engine.begin() as connection:
        connection.execute(insert(pages).values(id="gc-page", chapter_id=QUICK_WORKSPACE_CHAPTER_ID, ordinal=1, logical_source_path="gc.png"))
        connection.execute(insert(page_assets).values(page_id="gc-page", role="source", asset_id=referenced.id))

    with immediate_transaction(engine):
        result = storage.collect_garbage(batch_limit=1)

    assert result.marked == 0
    assert result.deleted_rows == 0


def test_orphan_object_reconciliation_honors_database_journal_and_grace(
    platform,
) -> None:
    data_root, engine = platform
    storage = AssetStorageService(data_root, engine)
    referenced = storage.publish_bytes(
        b"referenced",
        extension="bin",
        mime_type="application/octet-stream",
    )
    old_orphan = data_root / "objects" / "orphan.bin"
    young_orphan = data_root / "objects" / "young.bin"
    old_orphan.write_bytes(b"old")
    young_orphan.write_bytes(b"young")
    old_timestamp = (utcnow() - timedelta(hours=2)).timestamp()
    os.utime(old_orphan, (old_timestamp, old_timestamp))

    result = storage.reconcile_orphan_objects(grace_seconds=3600)

    assert result.scanned == 3
    assert result.deleted == 1
    assert result.protected == 1
    assert result.grace_retained == 1
    assert not old_orphan.exists()
    assert young_orphan.exists()
    assert storage.resolve_relative_path(referenced.relative_path).exists()


def test_consistency_checker_and_cli_report_storage_divergence(
    platform,
) -> None:
    data_root, engine = platform
    storage = AssetStorageService(data_root, engine)
    missing = storage.publish_bytes(
        b"missing",
        extension="bin",
        mime_type="application/octet-stream",
    )
    storage.resolve_relative_path(missing.relative_path).unlink()
    orphan = data_root / "objects" / "orphan.bin"
    orphan.write_bytes(b"orphan")

    report = ConsistencyChecker(
        data_root=data_root,
        engine=engine,
    ).check(include_vectors=False)
    assert report.ok is False
    assert report.missing_asset_files == (missing.id,)
    assert report.integrity_status_mismatches == (missing.id,)
    assert report.orphan_object_files == ("objects/orphan.bin",)

    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "scripts.check_v2_consistency",
            "--data-dir",
            str(data_root),
            "--skip-vectors",
        ],
        cwd=Path(__file__).resolve().parents[2],
        capture_output=True,
        check=False,
        text=True,
        timeout=30,
    )
    assert completed.returncode == 1
    payload = json.loads(completed.stdout)
    assert payload["ok"] is False
    assert payload["missing_asset_files"] == [missing.id]


def test_consistency_cli_is_directly_executable() -> None:
    completed = subprocess.run(
        [
            sys.executable,
            "scripts/check_v2_consistency.py",
            "--help",
        ],
        cwd=Path(__file__).resolve().parents[2],
        capture_output=True,
        check=False,
        text=True,
        timeout=30,
    )

    assert completed.returncode == 0
    assert "Check Saber Translator v2 storage consistency" in completed.stdout


def test_worker_maintenance_runs_only_when_due(platform) -> None:
    data_root, engine = platform
    current = [100.0]
    maintenance = WorkerMaintenance(
        data_root=data_root,
        engine=engine,
        interval_seconds=60,
        clock=lambda: current[0],
    )

    assert maintenance.run_if_due(force=True) is True
    assert maintenance.run_if_due() is False
    current[0] += 60
    assert maintenance.run_if_due() is True


def test_worker_maintenance_continues_after_failed_action(
    platform,
    monkeypatch,
) -> None:
    data_root, engine = platform
    maintenance = WorkerMaintenance(
        data_root=data_root,
        engine=engine,
        interval_seconds=60,
    )
    completed: list[str] = []

    def fail_recovery():
        raise RuntimeError("broken journal fixture")

    monkeypatch.setattr(maintenance.storage, "recover_journal", fail_recovery)
    monkeypatch.setattr(
        maintenance.vector_store,
        "collect_orphan_collections",
        lambda _engine: completed.append("vector_gc"),
    )

    assert maintenance.run_if_due(force=True) is True
    assert completed == ["vector_gc"]


def test_worker_maintenance_prunes_only_old_inactive_plugin_worktrees(
    platform,
) -> None:
    data_root, engine = platform
    with engine.begin() as connection:
        connection.execute(
            insert(jobs),
            [
                {
                    "id": "active-plugin-job",
                    "kind": "plugin_agent",
                    "status": "paused",
                    "config_json": "{}",
                    "latest_progress_json": _stored_job_progress("paused"),
                },
                {
                    "id": "terminal-plugin-job",
                    "kind": "plugin_agent",
                    "status": "completed",
                    "config_json": "{}",
                    "latest_progress_json": _stored_job_progress("completed"),
                },
            ],
        )
    root = data_root / "temp" / "jobs"
    worktrees = {
        name: root / name / "plugin-worktree"
        for name in (
            "active-plugin-job",
            "terminal-plugin-job",
            "missing-plugin-job",
        )
    }
    for worktree in worktrees.values():
        worktree.mkdir(parents=True)
        os.utime(worktree, (1, 1))

    removed = WorkerMaintenance(
        data_root=data_root,
        engine=engine,
    )._prune_plugin_worktrees()

    assert removed == 2
    assert worktrees["active-plugin-job"].is_dir()
    assert not worktrees["terminal-plugin-job"].exists()
    assert not worktrees["missing-plugin-job"].exists()


def test_settings_credentials_plugins_fonts_and_shared_limiter(platform) -> None:
    _data_root, engine = platform
    settings = SettingsRepository(engine)
    translation_payload = default_translation_settings()
    translation_payload["translation"]["provider"] = "custom"
    result = settings.save_transaction(
        settings=(
            SettingMutation(
                domain="translation",
                payload=translation_payload,
                base_revision=0,
            ),
        ),
        credentials_edits=(
            CredentialEdit(
                domain="web_import_firecrawl",
                provider="firecrawl",
                secret={"api_key": "never-return-me"},
                base_revision=0,
                client_ref="translation-fake",
            ),
        ),
        providers=(
            ProviderSettingMutation(
                domain="web_import_firecrawl",
                provider="firecrawl",
                payload={},
                base_revision=0,
                credential_edit_ref="translation-fake",
            ),
        ),
    )
    credential_summary = result["credentials"][0]
    assert credential_summary["hasKey"] is True
    assert credential_summary["secret"] == {"api_key": "never-return-me"}
    assert settings.credential_summaries()[0]["secret"] == {
        "api_key": "never-return-me"
    }

    credential_id = str(credential_summary["credentialId"])
    with engine.connect() as connection:
        version_id = connection.execute(
            select(credential_versions.c.id).where(
                credential_versions.c.credential_id == credential_id
            )
        ).scalar_one()
    assert settings.resolve_secret(version_id) == {"api_key": "never-return-me"}
    assert settings.resolve_provider_secret(
        domain="web_import_firecrawl",
        provider="firecrawl",
    ) == {"api_key": "never-return-me"}

    with pytest.raises(RevisionConflict, match="already exists"):
        settings.save_transaction(
            credentials_edits=(
                CredentialEdit(
                    domain="web_import_firecrawl",
                    provider="firecrawl",
                    secret={"api_key": "replacement-without-current-id"},
                    base_revision=0,
                    client_ref="invalid-replacement",
                ),
            ),
        )
    loaded = settings.load(domains=("web_import_firecrawl",))
    assert loaded["providerSettings"] == [
        {
            "domain": "web_import_firecrawl",
            "provider": "firecrawl",
            "revision": 1,
            "credentialVersionId": version_id,
            "payload": {},
        }
    ]

    idempotent_body = {
        "settings": [
            {
                "domain": "workflow_preferences",
                "payload": {
                    "rememberWorkflowModeEnabled": True,
                    "lastWorkflowMode": "hq-batch",
                },
                "baseRevision": 0,
            }
        ]
    }
    first, first_replayed = settings.save_transaction_idempotent(
        idempotency_key="settings-save-1",
        request_body=idempotent_body,
        settings=(
            SettingMutation(
                domain="workflow_preferences",
                payload={
                    "rememberWorkflowModeEnabled": True,
                    "lastWorkflowMode": "hq-batch",
                },
                base_revision=0,
            ),
        ),
    )
    second, second_replayed = settings.save_transaction_idempotent(
        idempotency_key="settings-save-1",
        request_body=idempotent_body,
        settings=(
            SettingMutation(
                domain="workflow_preferences",
                payload={
                    "rememberWorkflowModeEnabled": True,
                    "lastWorkflowMode": "hq-batch",
                },
                base_revision=0,
            ),
        ),
    )
    assert first == second
    assert first_replayed is False
    assert second_replayed is True

    with pytest.raises(RevisionConflict):
        settings.save_transaction(
            settings=(
                SettingMutation(
                    domain="translation",
                    payload=translation_payload,
                    base_revision=0,
                ),
            ),
            credentials_edits=(
                CredentialEdit(
                    domain="web_import_http",
                    provider="headers",
                    secret={"cookie": "must-rollback"},
                    base_revision=0,
                ),
            ),
        )
    with engine.connect() as connection:
        assert connection.execute(select(credentials.c.id)).scalars().all() == [
            credential_id
        ]

    limiter = ProviderRateLimiter(engine)
    first = limiter.acquire(
        provider="fake",
        credential_version_id=version_id,
        rpm_limit=1,
    )
    second = limiter.acquire(
        provider="fake",
        credential_version_id=version_id,
        rpm_limit=5,
    )
    assert first.allowed and not second.allowed and second.retry_after_seconds > 0


def test_provider_rate_limiter_retries_transient_sqlite_busy(
    platform,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _data_root, engine = platform
    limiter = ProviderRateLimiter(engine)
    saved = SettingsRepository(engine).save_transaction(
        credentials_edits=(
            CredentialEdit(
                domain="web_import_firecrawl",
                provider="firecrawl",
                secret={"api_key": "rate-limit-test-key"},
                base_revision=0,
            ),
        ),
    )
    credential_version_id = str(saved["credentials"][0]["credentialVersionId"])
    original_begin = engine.begin
    attempts = 0

    def flaky_begin():
        nonlocal attempts
        attempts += 1
        if attempts <= 2:
            raise sqlite3.OperationalError("database is locked")
        return original_begin()

    monkeypatch.setattr(engine, "begin", flaky_begin)
    monkeypatch.setattr(
        "src.backend_v2.storage.platform_repositories.time.sleep",
        lambda _seconds: None,
    )

    decision = limiter.acquire(
        provider="custom",
        credential_version_id=credential_version_id,
        rpm_limit=10,
    )

    assert decision.allowed is True
    assert attempts == 3


def test_provider_rate_limiter_stops_after_finite_sqlite_busy_retries(
    platform,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _data_root, engine = platform
    limiter = ProviderRateLimiter(engine)
    attempts = 0

    def locked_begin():
        nonlocal attempts
        attempts += 1
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(engine, "begin", locked_begin)
    monkeypatch.setattr(
        "src.backend_v2.storage.platform_repositories.time.sleep",
        lambda _seconds: None,
    )

    with pytest.raises(sqlite3.OperationalError, match="database is locked"):
        limiter.acquire(
            provider="custom",
            credential_version_id="00000000-0000-4000-8000-000000000001",
            rpm_limit=10,
        )

    assert attempts == 3


def test_settings_http_rejects_unknown_transaction_fields(platform) -> None:
    data_root, engine = platform
    app = Flask("settings-strict-contract-test")
    app.register_blueprint(
        create_settings_blueprint(data_root=data_root, engine=engine, profile=LOCAL_PROFILE)
    )
    client = app.test_client()

    top_level = client.put(
        "/api/v2/settings/transactions",
        headers={"Idempotency-Key": "settings-extra-top-level"},
        json={
            "settings": [],
            "bookSettings": [],
            "providerSettings": [],
            "credentialEdits": [],
            "legacySettings": [],
        },
    )
    assert top_level.status_code == 422
    assert "legacySettings" in top_level.get_data(as_text=True)

    nested = client.put(
        "/api/v2/settings/transactions",
        headers={"Idempotency-Key": "settings-extra-nested"},
        json={
            "settings": [
                {
                    "domain": "workflow_preferences",
                    "payload": {
                        "rememberWorkflowModeEnabled": True,
                        "lastWorkflowMode": "hq-batch",
                    },
                    "baseRevision": 0,
                    "legacyPayload": {},
                }
            ],
            "bookSettings": [],
            "providerSettings": [],
            "credentialEdits": [],
        },
    )
    assert nested.status_code == 422
    assert "legacyPayload" in nested.get_data(as_text=True)


def test_expired_settings_idempotency_key_can_be_reused(platform) -> None:
    _data_root, engine = platform
    settings = SettingsRepository(engine)
    first_body = {
        "settings": [{
            "domain": "workflow_preferences",
            "payload": {
                "rememberWorkflowModeEnabled": True,
                "lastWorkflowMode": "hq-batch",
            },
            "baseRevision": 0,
        }],
    }
    first, replayed = settings.save_transaction_idempotent(
        idempotency_key="reusable-settings-key",
        request_body=first_body,
        settings=(SettingMutation(
            domain="workflow_preferences",
            payload=first_body["settings"][0]["payload"],
            base_revision=0,
        ),),
    )
    assert replayed is False
    assert first["settings"][0]["revision"] == 1

    with engine.begin() as connection:
        connection.execute(
            update(idempotency_records)
            .where(
                idempotency_records.c.scope == "settings-transaction",
                idempotency_records.c.key == "reusable-settings-key",
            )
            .values(expires_at=utcnow() - timedelta(seconds=1))
        )

    second_body = {
        "settings": [{
            "domain": "workflow_preferences",
            "payload": {
                "rememberWorkflowModeEnabled": False,
                "lastWorkflowMode": "translate-current",
            },
            "baseRevision": 1,
        }],
    }
    second, replayed = settings.save_transaction_idempotent(
        idempotency_key="reusable-settings-key",
        request_body=second_body,
        settings=(SettingMutation(
            domain="workflow_preferences",
            payload=second_body["settings"][0]["payload"],
            base_revision=1,
        ),),
    )
    assert replayed is False
    assert second["settings"][0]["revision"] == 2


def test_clean_temporary_assets_replays_without_running_twice(
    platform,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data_root, engine = platform
    recover_calls = 0

    def recover_once(_storage: AssetStorageService) -> int:
        nonlocal recover_calls
        recover_calls += 1
        return 3

    monkeypatch.setattr(AssetStorageService, "recover_journal", recover_once)
    app = Flask("settings-maintenance-idempotency-test")
    app.register_blueprint(
        create_settings_blueprint(data_root=data_root, engine=engine, profile=LOCAL_PROFILE)
    )
    client = app.test_client()

    first = client.post(
        "/api/v2/maintenance/clean-temp",
        headers={"Idempotency-Key": "clean-temp-once"},
    )
    replayed = client.post(
        "/api/v2/maintenance/clean-temp",
        headers={"Idempotency-Key": "clean-temp-once"},
    )

    assert first.status_code == 200
    assert first.get_json() == {"recovered": 3}
    assert replayed.status_code == 200
    assert replayed.get_json() == first.get_json()
    assert replayed.headers["Idempotency-Replayed"] == "true"
    assert recover_calls == 1


def test_settings_transaction_rolls_back_settings_when_prompt_cas_fails(
    platform,
) -> None:
    _data_root, engine = platform
    settings = SettingsRepository(engine)
    prompt_repository = PromptRepository(engine)
    initial_setting = settings.save_transaction(
        settings=(
            SettingMutation(
                domain="workflow_preferences",
                payload={
                    "rememberWorkflowModeEnabled": True,
                    "lastWorkflowMode": "hq-batch",
                },
                base_revision=0,
            ),
        ),
    )["settings"][0]
    prompt = prompt_repository.create(
        prompt_type="batch_analysis",
        name="Atomic prompt",
        content="before",
    )

    with pytest.raises(RevisionConflict, match="prompt revision changed"):
        settings.save_transaction(
            settings=(
                SettingMutation(
                    domain="workflow_preferences",
                    payload={
                        "rememberWorkflowModeEnabled": False,
                        "lastWorkflowMode": "translate-current",
                    },
                    base_revision=int(initial_setting["revision"]),
                ),
            ),
            prompt_edits=(
                PromptMutation(
                    prompt_id=str(prompt["id"]),
                    name="Atomic prompt",
                    content="after",
                    base_revision=99,
                ),
            ),
        )

    loaded = settings.load(domains=("workflow_preferences",))
    assert loaded["settings"][0]["payload"] == {
        "rememberWorkflowModeEnabled": True,
        "lastWorkflowMode": "hq-batch",
    }
    current_prompt = prompt_repository.list("batch_analysis")[0]
    assert current_prompt["content"] == "before"
    assert current_prompt["revision"] == 1


def test_prompt_http_update_is_strict_and_returns_the_complete_resource(
    platform,
) -> None:
    data_root, engine = platform
    prompt = PromptRepository(engine).create(
        prompt_type="batch_analysis",
        name="Strict prompt",
        content="before",
    )
    app = Flask("settings-prompt-contract-test")
    app.register_blueprint(
        create_settings_blueprint(data_root=data_root, engine=engine, profile=LOCAL_PROFILE)
    )
    client = app.test_client()
    prompt_url = f'/api/v2/prompts/{prompt["id"]}'

    invalid_content = client.put(
        prompt_url,
        headers={"Idempotency-Key": "strict-prompt-content"},
        json={
            "name": "Strict prompt",
            "content": {"legacy": "value"},
            "baseRevision": 1,
        },
    )
    assert invalid_content.status_code == 422
    invalid_revision = client.put(
        prompt_url,
        headers={"Idempotency-Key": "strict-prompt-revision"},
        json={
            "name": "Strict prompt",
            "content": "after",
            "baseRevision": True,
        },
    )
    assert invalid_revision.status_code == 422

    updated = client.put(
        prompt_url,
        headers={"Idempotency-Key": "strict-prompt-valid"},
        json={
            "name": "Strict prompt",
            "content": "after",
            "baseRevision": 1,
        },
    )
    assert updated.status_code == 200
    assert updated.get_json() == {
        "id": prompt["id"],
        "type": "batch_analysis",
        "name": "Strict prompt",
        "content": "after",
        "revision": 2,
        "isFactoryDefault": False,
    }
    replayed = client.put(
        prompt_url,
        headers={"Idempotency-Key": "strict-prompt-valid"},
        json={
            "name": "Strict prompt",
            "content": "after",
            "baseRevision": 1,
        },
    )
    assert replayed.status_code == 200
    assert replayed.headers["Idempotency-Replayed"] == "true"
    assert replayed.get_json() == updated.get_json()
    assert PromptRepository(engine).list("batch_analysis")[0]["revision"] == 2


def test_prompt_http_create_replays_without_creating_a_duplicate(platform) -> None:
    data_root, engine = platform
    app = Flask("settings-prompt-create-idempotency-test")
    app.register_blueprint(
        create_settings_blueprint(data_root=data_root, engine=engine, profile=LOCAL_PROFILE)
    )
    client = app.test_client()
    payload = {
        "type": "batch_analysis",
        "name": "Idempotent prompt",
        "content": "content",
    }
    created = client.post(
        "/api/v2/prompts",
        headers={"Idempotency-Key": "create-prompt-once"},
        json=payload,
    )
    replayed = client.post(
        "/api/v2/prompts",
        headers={"Idempotency-Key": "create-prompt-once"},
        json=payload,
    )
    assert created.status_code == 201
    assert replayed.status_code == 201
    assert replayed.headers["Idempotency-Replayed"] == "true"
    assert replayed.get_json() == created.get_json()
    assert len(PromptRepository(engine).list("batch_analysis")) == 1


def test_prompt_content_has_no_arbitrary_size_gate(platform) -> None:
    _data_root, engine = platform
    content = "长提示词" * 50_001

    prompt = PromptRepository(engine).create(
        prompt_type="batch_analysis",
        name="Large prompt",
        content=content,
    )

    assert prompt["content"] == content


def test_prompt_reset_distinguishes_missing_and_non_factory_resources(platform) -> None:
    _data_root, engine = platform
    prompts = PromptRepository(engine)
    custom = prompts.create(
        prompt_type="batch_analysis",
        name="Custom prompt",
        content="content",
    )

    with pytest.raises(LookupError, match="prompt not found"):
        prompts.reset("00000000-0000-0000-0000-000000000000", base_revision=1)
    with pytest.raises(RevisionConflict, match="only factory prompts"):
        prompts.reset(str(custom["id"]), base_revision=1)


@pytest.mark.parametrize(
    ("message", "expected"),
    [
        ("429 rate limit exceeded for API key", "服务请求过于频繁，请稍后重试"),
        ("503 upstream unavailable", "服务暂时不可用，请稍后重试"),
        ("401 invalid API key", "API Key 无效或已过期"),
    ],
)
def test_provider_diagnostic_errors_classify_external_failures_before_credentials(
    message: str,
    expected: str,
) -> None:
    assert ProviderDiagnostics._friendly_error(RuntimeError(message)) == expected


def test_settings_http_transaction_updates_prompts_idempotently(platform) -> None:
    data_root, engine = platform
    prompt = PromptRepository(engine).create(
        prompt_type="batch_analysis",
        name="Transaction prompt",
        content="before",
    )
    app = Flask("settings-prompt-transaction-test")
    app.register_blueprint(
        create_settings_blueprint(data_root=data_root, engine=engine, profile=LOCAL_PROFILE)
    )
    client = app.test_client()
    payload = {
        "promptEdits": [{
            "id": prompt["id"],
            "name": "Transaction prompt",
            "content": "after",
            "baseRevision": 1,
        }],
    }

    saved = client.put(
        "/api/v2/settings/transactions",
        headers={"Idempotency-Key": "prompt-transaction"},
        json=payload,
    )
    replayed = client.put(
        "/api/v2/settings/transactions",
        headers={"Idempotency-Key": "prompt-transaction"},
        json=payload,
    )

    assert saved.status_code == 200
    assert saved.get_json()["prompts"] == [{
        "id": prompt["id"],
        "type": "batch_analysis",
        "name": "Transaction prompt",
        "content": "after",
        "revision": 2,
        "isFactoryDefault": False,
    }]
    assert replayed.status_code == 200
    assert replayed.headers["Idempotency-Replayed"] == "true"
    assert replayed.get_json() == saved.get_json()
    assert PromptRepository(engine).list("batch_analysis")[0]["revision"] == 2


def test_settings_http_accepts_true_type_collections(platform) -> None:
    data_root, engine = platform
    source_path = next(
        font.path for font in bundled_font_files() if font.path.name == "ALGER.TTF"
    )
    source_font = TTFont(source_path)
    collection = TTCollection()
    collection.fonts = [source_font]
    payload = BytesIO()
    collection.save(payload)
    source_font.close()

    app = Flask("settings-font-collection-test")
    app.register_blueprint(
        create_settings_blueprint(data_root=data_root, engine=engine, profile=LOCAL_PROFILE)
    )
    client = app.test_client()
    response = client.post(
        "/api/v2/fonts",
        headers={"Idempotency-Key": "upload-font-collection"},
        data={"file": (BytesIO(payload.getvalue()), "custom.ttc")},
        content_type="multipart/form-data",
    )
    replayed = client.post(
        "/api/v2/fonts",
        headers={"Idempotency-Key": "upload-font-collection"},
        data={"file": (BytesIO(payload.getvalue()), "custom.ttc")},
        content_type="multipart/form-data",
    )

    assert response.status_code == 201
    assert replayed.status_code == 201
    assert replayed.headers["Idempotency-Replayed"] == "true"
    assert replayed.get_json() == response.get_json()
    uploaded = response.get_json()
    assert uploaded == {
        "id": uploaded["id"],
        "scope": "private",
        "displayName": "custom",
        "isDefault": False,
    }
    uploaded_id = uploaded["id"]
    listed = client.get("/api/v2/fonts").get_json()["items"]
    assert any(
        item["id"] == uploaded_id
        and item["scope"] == "private"
        and item["displayName"] == "custom"
        for item in listed
    )
    assert sum(item["scope"] == "private" for item in listed) == 1


def test_insight_provider_accepts_its_snake_case_openai_wire_contract(
    platform,
) -> None:
    _data_root, engine = platform
    settings = SettingsRepository(engine)
    card = add_model_card(settings, "siliconflow", "Qwen/Qwen3.6-27B", "vision")
    settings.save_transaction(
        providers=(
            ProviderSettingMutation(
                domain="insight_vlm",
                provider=card,
                payload={
                    "imageMaxSize": 1280,
                    "openaiOptions": {
                        "request": {
                            "force_json_output": False,
                            "temperature": 0.3,
                            "extra_body": {},
                        },
                        "execution": {
                            "use_stream": True,
                            "rpm_limit": 0,
                            "transport_retries": 1,
                            "business_retries": 0,
                        },
                    },
                },
                base_revision=0,
            ),
        ),
    )

    loaded = settings.load(domains=("insight_vlm",))
    assert loaded["providerSettings"][0]["payload"]["openaiOptions"][
        "request"
    ]["force_json_output"] is False


def test_v2_provider_diagnostics_use_the_model_card_request_and_routes(
    platform,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data_root, engine = platform
    settings = SettingsRepository(engine)
    diagnostics = ProviderDiagnostics(settings)
    captured: dict[str, object] = {}

    def list_models(request):
        captured["api_key"] = request.api_key
        return [{"id": "gpt-test", "name": "gpt-test"}]

    monkeypatch.setattr(diagnostics.chat, "list_models", list_models)
    assert diagnostics.model_catalog(
        {
            "provider": "custom",
            "baseUrl": "https://example.test/v1",
            "secret": {"api_key": "draft-key"},
        }
    ) == {
        "models": [{"id": "gpt-test", "name": "gpt-test"}],
    }
    assert captured == {"api_key": "draft-key"}

    with pytest.raises(ValueError, match="exactly: api_key"):
        diagnostics.model_catalog(
            {
                "provider": "openai",
                "secret": {"apiKey": "retired-field-name"},
            }
        )

    monkeypatch.setattr(
        ProviderDiagnostics,
        "model_catalog",
        lambda _self, body: {
            "models": [{"id": str(body["provider"]), "name": "model"}],
        },
    )
    monkeypatch.setattr(
        ProviderDiagnostics,
        "connection_test",
        lambda _self, kind, _body: {
            "success": True,
            "message": f"{kind} ok",
        },
    )
    app = Flask("settings-diagnostics-test")
    app.register_blueprint(
        create_settings_blueprint(data_root=data_root, engine=engine, profile=LOCAL_PROFILE)
    )
    client = app.test_client()

    catalog = client.post(
        "/api/v2/model-catalog",
        json={"provider": "openai"},
    )
    assert catalog.status_code == 200
    assert catalog.get_json()["models"][0]["id"] == "openai"
    tested = client.post(
        "/api/v2/connection-tests/online_model",
        json={"provider": "openai", "operation": "text", "model": "gpt-test"},
    )
    assert tested.status_code == 200
    assert tested.get_json() == {"success": True, "message": "online_model ok"}
    unsupported = client.post(
        "/api/v2/connection-tests/not-real",
        json={},
    )
    assert unsupported.status_code == 422


def test_provider_diagnostics_allow_uncredentialed_local_ai_vision(
    platform,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    _data_root, engine = platform
    diagnostics = ProviderDiagnostics(SettingsRepository(engine))
    captured: dict[str, object] = {}

    def list_models(request):
        captured["catalog_api_key"] = request.api_key
        return [{"id": "local-vision", "name": "local-vision"}]

    def complete_vision(request):
        captured["vision_api_key"] = request.api_key
        return "Saber OCR test 123"

    monkeypatch.setattr(diagnostics.chat, "list_models", list_models)
    monkeypatch.setattr(diagnostics.chat, "complete_vision", complete_vision)
    body = {
        "provider": "custom",
        "domain": "ai_vision_ocr",
        "baseUrl": "http://localhost:8000/v1",
    }

    assert diagnostics.model_catalog(body) == {
        "models": [{"id": "local-vision", "name": "local-vision"}],
    }
    with caplog.at_level(logging.INFO, logger="saber.user"):
        result = diagnostics.connection_test(
            "ai_vision_ocr",
            {**body, "model": "local-vision", "prompt": "Read the text."},
        )

    assert result == {"success": True, "message": "连接成功：Saber OCR test 123"}
    assert captured == {"catalog_api_key": "", "vision_api_key": ""}
    messages = "\n".join(record.getMessage() for record in caplog.records)
    assert "开始测试「视觉 OCR」连接" in messages
    assert "「视觉 OCR」连接测试完成" in messages
    assert "连接成功：Saber OCR test 123" in messages


def test_browser_dom_agent_model_catalog(platform, monkeypatch: pytest.MonkeyPatch) -> None:
    _data_root, engine = platform
    diagnostics = ProviderDiagnostics(SettingsRepository(engine))
    captured = []

    def list_models(request):
        captured.append(request)
        return [{"id": "browser-vision", "name": "browser-vision"}]

    monkeypatch.setattr(diagnostics.chat, "list_models", list_models)
    result = diagnostics.model_catalog({
        "domain": "browser_dom_agent",
        "provider": "custom",
        "baseUrl": "http://localhost:8000/v1",
        "secret": {"api_key": "fixture-key"},
    })
    assert result == {"models": [{"id": "browser-vision", "name": "browser-vision"}]}
    assert len(captured) == 1
    assert captured[0].api_key == "fixture-key"
    assert captured[0].base_url == "http://localhost:8000/v1"


def test_model_catalog_reports_provider_transport_failure(
    platform,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data_root, engine = platform
    diagnostics = ProviderDiagnostics(SettingsRepository(engine))
    body = {
        "provider": "custom",
        "domain": "translation",
        "baseUrl": "http://127.0.0.1:65530/v1",
    }

    def connection_refused(_request):
        raise httpx.ConnectError("本地化的连接失败消息")

    monkeypatch.setattr(diagnostics.chat, "list_models", connection_refused)
    with pytest.raises(ProviderDiagnosticUnavailable, match="无法连接到服务"):
        diagnostics.model_catalog(body)

    def allocation_failed(_request):
        raise MemoryError("catalog allocation failed")

    monkeypatch.setattr(diagnostics.chat, "list_models", allocation_failed)
    with pytest.raises(MemoryError, match="allocation failed"):
        diagnostics.model_catalog(body)

    def provider_unavailable(_self, _body):
        raise ProviderDiagnosticUnavailable("无法连接到服务")

    monkeypatch.setattr(
        ProviderDiagnostics,
        "model_catalog",
        provider_unavailable,
    )
    app = Flask("settings-model-catalog-provider-unavailable-test")
    app.register_blueprint(
        create_settings_blueprint(data_root=data_root, engine=engine, profile=LOCAL_PROFILE)
    )
    response = app.test_client().post("/api/v2/model-catalog", json=body)
    assert response.status_code == 502
    assert response.get_json() == {
        "error": {
            "code": "provider_unavailable",
            "message": "无法连接到服务",
        }
    }


def test_provider_diagnostics_enforce_capabilities_and_fatal_memory_errors(
    platform,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _data_root, engine = platform
    diagnostics = ProviderDiagnostics(SettingsRepository(engine))

    monkeypatch.setattr(
        diagnostics.chat,
        "complete_vision",
        lambda _request: "vision ok",
    )
    assert diagnostics.connection_test(
        "vlm",
        {
            "provider": "deepseek",
            "model": "deepseek-chat",
            "secret": {"api_key": "test-key"},
        },
    )["success"] is True

    with pytest.raises(ValueError, match="does not support vision"):
        diagnostics.connection_test(
            "ai_vision_ocr",
            {
                "provider": "jina",
                "model": "deepseek-chat",
                "secret": {"ai_vision_api_key": "test-key"},
            },
        )
    with pytest.raises(ValueError, match="does not support translation"):
        diagnostics.connection_test(
            "ai_translate",
            {
                "provider": "jina",
                "domain": "translation",
                "model": "qwen-test",
                "secret": {"api_key": "test-key"},
            },
        )

    def fail_with_memory(_kind, _body):
        raise MemoryError("diagnostic allocation failed")

    monkeypatch.setattr(diagnostics, "_run_test", fail_with_memory)
    with pytest.raises(MemoryError, match="allocation failed"):
        diagnostics.connection_test("lama_repair", {})


def test_provider_diagnostics_do_not_report_failed_firecrawl_as_success(
    platform,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _data_root, engine = platform
    diagnostics = ProviderDiagnostics(SettingsRepository(engine))

    class FailedResponse:
        def raise_for_status(self) -> None:
            raise RuntimeError("Firecrawl status 500")

    monkeypatch.setattr(
        "src.backend_v2.settings.diagnostics.httpx.get",
        lambda *_args, **_kwargs: FailedResponse(),
    )
    result = diagnostics.connection_test(
        "firecrawl",
        {"secret": {"api_key": "test-key"}},
    )
    assert result == {
        "success": False,
        "message": "服务暂时不可用，请稍后重试",
    }


def test_provider_diagnostics_reject_retired_credential_id(platform) -> None:
    _data_root, engine = platform
    diagnostics = ProviderDiagnostics(SettingsRepository(engine))
    with pytest.raises(ValueError, match="credentialId"):
        diagnostics.model_catalog(
            {
                "provider": "openai",
                "credentialId": "retired-indirect-secret-selector",
            }
        )


def test_settings_http_transaction_returns_the_saved_secret_to_the_settings_ui(
    platform,
) -> None:
    data_root, engine = platform
    app = Flask("settings-credential-persistence-test")
    app.register_blueprint(
        create_settings_blueprint(data_root=data_root, engine=engine, profile=LOCAL_PROFILE)
    )
    client = app.test_client()
    secret = "sk-return-to-settings-ui"
    connection = {"id": str(uuid4()), "provider": "deepseek", "baseUrl": ""}
    card = {"id": str(uuid4()), "connection": connection, "modelName": "deepseek-chat",
            "operation": "text", "extraBody": {}}

    saved = client.put(
        "/api/v2/settings/transactions",
        headers={"Idempotency-Key": "save-translation-credential"},
        json={
            "settings": [{
                "domain": "online_models", "baseRevision": 0,
                "payload": {"providerDefaults": {"deepseek": connection}, "models": [card]},
            }],
            "credentialEdits": [{
                "domain": "online_model_connection",
                "provider": connection["id"],
                "secret": {"api_key": secret},
                "baseRevision": 0,
                "clientRef": "translation-deepseek",
            }],
        },
    )
    assert saved.status_code == 200
    assert saved.get_json()["credentials"][0]["secret"] == {"api_key": secret}

    loaded = client.get("/api/v2/settings?domains=online_models")
    assert loaded.status_code == 200
    document = loaded.get_json()
    assert document["credentials"] == [
        {
            "credentialId": document["credentials"][0]["credentialId"],
            "credentialVersionId": document["credentials"][0][
                "credentialVersionId"
            ],
            "currentVersion": 1,
            "domain": "online_model_connection",
            "hasKey": True,
            "provider": connection["id"],
            "revision": 1,
            "secret": {"api_key": secret},
        }
    ]
    assert document["settings"][0]["payload"]["models"] == [card]
    assert SettingsRepository(engine).resolve_secret(
        document["credentials"][0]["credentialVersionId"],
    ) == {"api_key": secret}


def test_settings_http_rejects_empty_transaction(platform) -> None:
    data_root, engine = platform
    app = Flask("settings-empty-transaction-test")
    app.register_blueprint(
        create_settings_blueprint(data_root=data_root, engine=engine, profile=LOCAL_PROFILE)
    )
    response = app.test_client().put(
        "/api/v2/settings/transactions",
        headers={"Idempotency-Key": "empty-settings-transaction"},
        json={},
    )
    assert response.status_code == 422
    assert response.get_json()["error"]["code"] == "validation_error"
