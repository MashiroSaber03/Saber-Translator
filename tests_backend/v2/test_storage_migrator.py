from contextlib import closing
import json
from pathlib import Path
import shutil
import sqlite3
import subprocess
import sys

import psutil
import pytest

from src.version import STORAGE_VERSION, parse_version
from src.backend_v2.storage.lifecycle import initialize_database, schema_smoke_test
from src.storage_migrator.contracts import StorageError, contract_sql, file_hash, read_identity, validate_schema
from src.storage_migrator.control import DataRootLock, DataRootAlreadyLocked, business_ready, atomic_json, control_root, registered_process, wait_for_children
from src.storage_migrator.registry import Migration, migration_chain
from src.storage_migrator.runner import StorageManager, OWNER_FILE
from src.storage_migrator.paths import filesystem_path


@pytest.fixture(scope="module")
def baseline(tmp_path_factory):
    root = tmp_path_factory.mktemp("version-baseline") / "data"
    initialize_database(root)
    # The migration protocol fixtures need existing files, not real font payloads.
    with closing(sqlite3.connect(root / "saber.sqlite3")) as db, db:
        db.execute("ALTER TABLE pages DROP COLUMN is_manually_annotated")
        db.execute("ALTER TABLE pages DROP COLUMN reading_order_json")
        # Use the actual historical contract, not today's schema with an old label.
        for table in ("page_assets", "jobs", "continuation_projects", "continuation_image_versions",
                      "continuation_project_reference_assets"):
            original_ddl = next(statement for statement in contract_sql("3.5.1").split(";")
                                if statement.lstrip().startswith(f"CREATE TABLE {table} ("))
            indexes = [row[0] for row in db.execute(
                "SELECT sql FROM sqlite_master WHERE type='index' AND tbl_name=? AND sql IS NOT NULL", (table,)
            )]
            db.execute(f"DROP TABLE {table}")
            db.execute(original_ddl)
            for sql in indexes:
                db.execute(sql)
        db.execute("UPDATE schema_metadata SET storage_version='3.5.1'")
        for (relative,) in db.execute("SELECT relative_path FROM fonts"):
            path = root / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"font fixture")
    return root


@pytest.fixture
def root(tmp_path, baseline):
    result = tmp_path / "data"
    shutil.copytree(baseline, result)
    (result / "objects").mkdir(exist_ok=True)
    (result / "objects" / "saved.txt").write_text("用户已保存的成果", encoding="utf-8")
    return result


def convert(root):
    with closing(sqlite3.connect(root / "saber.sqlite3")) as db, db:
        db.execute("ALTER TABLE app_settings ADD COLUMN migration_test TEXT")
    (root / "objects" / "saved.txt").write_text("已转换的成果", encoding="utf-8")


def sql_for(version):
    sql = contract_sql("3.5.1")
    if version != "3.5.1":
        sql += "\nALTER TABLE app_settings ADD COLUMN migration_test TEXT;"
    return sql


def manager(root, **kwargs):
    return StorageManager(root, "local", target="3.6.0", steps=(Migration("3.5.1", "3.6.0", convert),), sql_for=sql_for, **kwargs)


def test_version_numeric_and_registry():
    assert STORAGE_VERSION == "3.5.13"
    assert parse_version("3.5.13") > parse_version("3.5.12")
    for value in ("3.5", "3.05.0", "3.6.0-rc1", "v3.5.1"):
        with pytest.raises(ValueError):
            parse_version(value)
    with pytest.raises(StorageError, match="降级"):
        migration_chain("3.6.0", "3.5.1")
    with pytest.raises(StorageError, match="缺少"):
        migration_chain("3.5.1", "3.6.1", [Migration("3.5.1", "3.6.0")])


def test_current_check_and_readonly_cli(root):
    from src.storage_migrator.v3_5_3 import convert as add_user_masks
    from src.storage_migrator.v3_5_4 import convert as add_editor_documents
    from src.storage_migrator.v3_5_5 import convert as add_manual_marker
    from src.storage_migrator.v3_5_6 import convert as add_font_matching
    add_user_masks(root)
    add_editor_documents(root)
    add_manual_marker(root)
    add_font_matching(root)
    from src.storage_migrator.v3_5_9 import convert as add_upscale_assets
    add_upscale_assets(root)
    from src.storage_migrator.v3_5_11 import convert as add_reading_order
    add_reading_order(root)
    from src.storage_migrator.v3_5_12 import convert as add_continuation_episodes
    add_continuation_episodes(root)
    from src.storage_migrator.v3_5_13 import convert as add_continuation_production
    add_continuation_production(root)
    with closing(sqlite3.connect(root / "saber.sqlite3")) as db, db:
        db.execute("UPDATE schema_metadata SET storage_version=?", (STORAGE_VERSION,))
    assert StorageManager(root, "local").check()["status"] == "current"
    result = subprocess.run([sys.executable, "saber_v2.py", "--role", "storage-migrator", "--action", "check", "--data-dir", str(root)], capture_output=True, text=True, encoding="utf-8")
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["status"] == "current"
    assert not control_root(root).exists()


def test_manual_marker_upgrade_preserves_existing_pages_and_artwork(root):
    import uuid

    with StorageManager(root, "local", target="3.5.4") as migration:
        migration.prepare(initialize_database)
        migration.before_start()
        migration.confirm_ready()
    page_id = str(uuid.uuid4())
    with closing(sqlite3.connect(root / "saber.sqlite3")) as db, db:
        chapter_id = db.execute("SELECT id FROM chapters LIMIT 1").fetchone()[0]
        db.execute("INSERT INTO pages(id,chapter_id,ordinal,logical_source_path,document_revision) VALUES(?,?,?,?,?)",
                   (page_id, chapter_id, 1, "saved-page.png", 41))
        before = db.execute("SELECT * FROM pages WHERE id=?", (page_id,)).fetchone()
    artwork = (root / "objects" / "saved.txt").read_bytes()
    with StorageManager(root, "local") as migration:
        assert migration.prepare(initialize_database)["status"] == "awaiting_health"
        migration.before_start()
        migration.confirm_ready()
        assert migration.check()["status"] == "current"
    with closing(sqlite3.connect(root / "saber.sqlite3")) as db:
        after = db.execute("SELECT * FROM pages WHERE id=?", (page_id,)).fetchone()
        assert after == (*before, 0, None)
        validate_schema(db, contract_sql(STORAGE_VERSION))
    assert (root / "objects" / "saved.txt").read_bytes() == artwork


def test_continuation_upgrade_preserves_legacy_draft_and_adopted_artwork(root):
    from io import BytesIO
    from uuid import uuid4

    from PIL import Image
    from sqlalchemy import select

    from src.backend_v2.insight.continuation import ContinuationRepository
    from src.backend_v2.insight.continuation_delivery import continuation_export_images
    from src.backend_v2.storage.assets import AssetStorageService
    from src.backend_v2.storage.database import create_sqlite_engine
    from src.backend_v2.storage.schema import continuation_projects

    with StorageManager(root, "local", target="3.5.10") as migration:
        migration.prepare(initialize_database)
        migration.before_start()
        migration.confirm_ready()

    database = root / "saber.sqlite3"
    engine = create_sqlite_engine(database)
    storage = AssetStorageService(root, engine)
    artwork = []
    try:
        for color in ("black", "white"):
            data = BytesIO()
            with Image.new("RGB", (12, 18), color) as image:
                image.save(data, format="PNG")
            artwork.append(storage.publish_bytes(data.getvalue(), extension="png", mime_type="image/png"))
    finally:
        engine.dispose()
    book_id, project_id, page_id, script_id, run_id = [str(uuid4()) for _ in range(5)]
    draft_payload = {
        "storyText": "旧分镜", "continuityText": "", "dialogueText": "出发吧。",
        "finalPrompt": "原绘制说明", "characters": [], "status": "ready",
    }
    draft = json.dumps(draft_payload, ensure_ascii=False)
    original_config = json.dumps({
        "pageCount": 1, "styleReferencePages": 1, "direction": "",
        "analysisInputFingerprint": "0" * 64,
        "analysisInputs": [
            {"resultId": str(uuid4()), "pageId": str(uuid4()), "pageNumber": 1,
             "currentSourceChecksum": artwork[0].checksum},
        ],
    })
    with closing(sqlite3.connect(database)) as db, db:
        db.execute("INSERT INTO books(id,title) VALUES(?,?)", (book_id, "旧漫画"))
        db.execute("INSERT INTO analysis_runs(id,book_id,scope,status,config_json) VALUES(?,?,'full','completed','{}')",
                   (run_id, book_id))
        db.execute("INSERT INTO continuation_projects(id,book_id,source_run_id,revision,payload_json) VALUES(?,?,?,5,?)",
                   (project_id, book_id, run_id, original_config))
        db.execute("INSERT INTO continuation_scripts(id,project_id,revision,content) VALUES(?,?,3,'旧剧本')",
                   (script_id, project_id))
        db.execute("INSERT INTO continuation_pages(id,project_id,ordinal,revision,payload_json) VALUES(?,?,1,7,?)",
                   (page_id, project_id, draft))
        for version, asset in enumerate(artwork, 1):
            db.execute("""INSERT INTO continuation_image_versions(
                id,continuation_page_id,asset_id,thumbnail_asset_id,version,is_active) VALUES(?,?,?,?,?,?)""",
                       (str(uuid4()), page_id, asset.id, asset.id, version, version == 2))
        db.execute("INSERT INTO continuation_project_reference_assets(project_id,ordinal,asset_id) VALUES(?,1,?)",
                   (project_id, artwork[0].id))
    with StorageManager(root, "local") as migration:
        assert migration.prepare(initialize_database)["status"] == "awaiting_health"
        migration.before_start()
        migration.confirm_ready()
        assert migration.check()["status"] == "current"

    with closing(sqlite3.connect(database)) as db:
        validate_schema(db, contract_sql(STORAGE_VERSION))
        assert db.execute("SELECT episode, source_run_id, revision FROM continuation_projects WHERE id=?",
                          (project_id,)).fetchone() == (1, run_id, 5)
        assert db.execute("SELECT revision, content FROM continuation_scripts WHERE id=?",
                          (script_id,)).fetchone() == (3, "旧剧本")
        assert db.execute("SELECT revision, payload_json FROM continuation_pages WHERE id=?",
                          (page_id,)).fetchone() == (7, draft)
        assert db.execute("""SELECT version, is_active, asset_id, dialogue_layout_json, generation_json, review_json
            FROM continuation_image_versions WHERE continuation_page_id=? ORDER BY version""", (page_id,)).fetchall() == [
            (1, 0, artwork[0].id, None, None, None), (2, 1, artwork[1].id, None, None, None),
        ]
        assert db.execute("""SELECT asset_id, is_style, scene_references_json
            FROM continuation_project_reference_assets WHERE project_id=?""", (project_id,)).fetchone() == (
            artwork[0].id, 1, None,
        )
    for asset in artwork:
        assert file_hash(root / asset.relative_path) == asset.checksum

    engine = create_sqlite_engine(database)
    try:
        reopened = ContinuationRepository(engine).bootstrap(book_id=book_id)["project"]
        assert reopened["script"]["content"] == "旧剧本"
        assert reopened["pages"][0]["payload"] == draft_payload
        assert [(image["assetId"], image["active"]) for image in reopened["pages"][0]["imageVersions"]] == [
            (artwork[1].id, True), (artwork[0].id, False),
        ]
        with engine.connect() as connection:
            project = connection.execute(select(continuation_projects).where(
                continuation_projects.c.id == project_id,
            )).mappings().one()
            assert continuation_export_images(connection, project) == [{"ordinal": 1, "assetId": artwork[1].id}]
    finally:
        engine.dispose()


def test_online_model_upgrade_reuses_connection_and_preserves_feature_overrides(root):
    from hashlib import sha256
    from uuid import uuid4

    from src.backend_v2.storage.database import create_sqlite_engine
    from src.backend_v2.storage.defaults import default_translation_settings
    from src.backend_v2.storage.platform_repositories import SettingsRepository

    with StorageManager(root, "local", target="3.5.6") as migration:
        migration.prepare(initialize_database)
        migration.before_start()
        migration.confirm_ready()
    database = root / "saber.sqlite3"
    first_key = "fixture-shared-credential"
    versions = {}
    with closing(sqlite3.connect(database)) as db, db:
        db.execute("DELETE FROM app_settings WHERE domain='online_models'")
        db.execute(
            "INSERT INTO app_settings(domain,payload_json) VALUES('custom_ai_profiles',?)",
            (json.dumps({"profiles": [{
                "id": "99999999-9999-4999-8999-999999999999", "name": "Legacy vision preset",
                "kind": "chatVision", "model": "vision-preset", "baseUrl": "https://preset.invalid/v1",
            }]}),),
        )
        defaults = default_translation_settings()
        for domain, field, section, temperature_hint in (
            ("translation", "api_key", "translation", "low"),
            ("ai_vision_ocr", "ai_vision_api_key", "aiVisionOcr", "high"),
        ):
            options = defaults[section]["openaiOptions"]
            options["request"]["extraBody"] = {"service_tier": "auto", "reasoning_effort": temperature_hint}
            settings = {"modelName": "same-model", "customBaseUrl": "https://legacy.invalid/v1", "openaiOptions": options}
            credential_id, version_id = str(uuid4()), str(uuid4())
            versions[domain] = version_id
            secret = json.dumps({field: first_key})
            db.execute("INSERT INTO credentials(id,domain,provider) VALUES(?,?,'custom')", (credential_id, domain))
            db.execute("INSERT INTO credential_versions(id,credential_id,version,secret_json,key_fingerprint) VALUES(?,?,1,?,?)",
                       (version_id, credential_id, secret, sha256(secret.encode()).hexdigest()))
            db.execute("INSERT INTO credential_current_versions(credential_id,credential_version_id,revision) VALUES(?,?,1)",
                       (credential_id, version_id))
            db.execute("INSERT INTO provider_settings(domain,provider,payload_json,credential_version_id) VALUES(?,'custom',?,?)",
                       (domain, json.dumps(settings), version_id))
        saved = json.loads(db.execute("SELECT payload_json FROM app_settings WHERE domain='translation'").fetchone()[0])
        saved["translation"]["provider"] = saved["aiVisionOcr"]["provider"] = "custom"
        db.execute("UPDATE app_settings SET payload_json=? WHERE domain='translation'", (json.dumps(saved),))
        db.execute("UPDATE chapters SET settings_memory_json=?", (json.dumps({"translation": {
            "provider": "custom", "modelName": "obsolete", "customBaseUrl": "https://obsolete.invalid/v1",
        }}),))

    with StorageManager(root, "local", target="3.5.7") as migration:
        assert migration.prepare(initialize_database)["status"] == "awaiting_health"
        migration.before_start()
        migration.confirm_ready()
    with closing(sqlite3.connect(database)) as db, db:
        legacy = json.loads(db.execute(
            "SELECT payload_json FROM app_settings WHERE domain='online_models'",
        ).fetchone()[0])
        original = next(row for row in legacy["models"] if row["modelName"] == "same-model")
        connection = next(row for row in legacy["connections"] if row["id"] == original["connectionId"])
        peer = {**original, "id": "11111111-1111-4111-8111-111111111111", "modelName": "other-model"}
        recent = {**connection, "id": "22222222-2222-4222-8222-222222222222", "baseUrl": "https://recent.invalid/v1"}
        legacy["models"].append(peer)
        legacy["connections"].append(recent)
        db.execute("UPDATE app_settings SET payload_json=? WHERE domain='online_models'", (json.dumps(legacy),))
    with StorageManager(root, "local") as migration:
        assert migration.prepare(initialize_database)["status"] == "awaiting_health"
        migration.before_start()
        migration.confirm_ready()
    engine = create_sqlite_engine(database)
    try:
        repository = SettingsRepository(engine)
        ui = repository.load(domains=("online_models", "translation", "ai_vision_ocr"))
        catalog = next(row["payload"] for row in ui["settings"] if row["domain"] == "online_models")
        saved = {(row["modelName"], row["operation"]): row for row in catalog["models"]}
        text_card, vision_card = saved["same-model", "text"], saved["same-model", "vision"]
        assert {operation for model, operation in saved if model == "vision-preset"} == {"text", "vision"}
        assert catalog["providerDefaults"] == {"custom": recent}
        assert original["id"] in {text_card["id"], vision_card["id"]}
        assert peer["id"] in {saved["other-model", "text"]["id"], saved["other-model", "vision"]["id"]}
        assert text_card["connection"] == vision_card["connection"] == connection
        assert text_card["extraBody"] == vision_card["extraBody"] == {"service_tier": "auto"}
        app = next(row["payload"] for row in ui["settings"] if row["domain"] == "translation")
        assert app["translation"]["onlineModelId"] == text_card["id"]
        assert app["aiVisionOcr"]["onlineModelId"] == vision_card["id"]
        resolved = repository.load(domains=("translation", "ai_vision_ocr"), runtime=True)
        assert {
            row["domain"]: row["payload"]["openaiOptions"]["request"]["extraBody"]
            for row in resolved["providerSettings"]
        } == {
            "translation": {"service_tier": "auto", "reasoning_effort": "low"},
            "ai_vision_ocr": {"service_tier": "auto", "reasoning_effort": "high"},
        }
        assert {row["payload"]["customBaseUrl"] for row in resolved["providerSettings"]} == {connection["baseUrl"]}
        assert all(repository.resolve_secret(row["credentialVersionId"]) == {"api_key": first_key}
                   for row in resolved["providerSettings"])
        assert repository.resolve_secret(versions["translation"]) == {"api_key": first_key}
        with closing(sqlite3.connect(database)) as db:
            memory, = db.execute("SELECT settings_memory_json FROM chapters").fetchone()
        assert json.loads(memory)["translation"] == {"provider": text_card["id"]}
    finally:
        engine.dispose()


def test_atomic_upgrade_keeps_legacy_profiles_missing_required_addresses(root):
    from hashlib import sha256
    from uuid import uuid4

    from src.backend_v2.settings.online_models import REFERENCE, SLOT
    from src.backend_v2.settings.validation import insight_model_options
    from src.backend_v2.storage.database import create_sqlite_engine
    from src.backend_v2.storage.platform_repositories import SettingsRepository

    with StorageManager(root, "local", target="3.5.6") as migration:
        migration.prepare(initialize_database)
        migration.before_start()
        migration.confirm_ready()

    database = root / "saber.sqlite3"
    unfinished = (
        ("insight_chat", "custom", "legacy-chat", ""),
        ("insight_vlm", "custom", "legacy-vision", ""),
        ("insight_image_gen", "gpt2api", "legacy-image", " \t"),
    )
    usable = (
        ("insight_vlm", "openai", "configured-vision", ""),
        ("insight_embedding", "custom", "configured-embedding", "https://legacy.invalid/v1"),
    )
    preserved = {}
    with closing(sqlite3.connect(database)) as db, db:
        owner, raw = db.execute("SELECT owner_user_id,payload_json FROM app_settings WHERE domain='insight'").fetchone()
        settings = json.loads(raw)
        settings.pop("imageEdit")
        for section, provider in (("chat", "custom"), ("vlm", "openai"), ("embedding", "custom"), ("imageGen", "gpt2api")):
            settings[section] = {"provider": provider}
        db.execute("UPDATE app_settings SET payload_json=? WHERE owner_user_id=? AND domain='insight'",
                   (json.dumps(settings), owner))

        for domain, provider, model, address in (*unfinished, *usable):
            credential_id, version_id = str(uuid4()), str(uuid4())
            secret = json.dumps({"api_key": f"fixture-key-{model}"})
            payload = json.dumps({**insight_model_options(domain), "modelName": model, "customBaseUrl": address})
            db.execute("INSERT INTO credentials(id,owner_user_id,domain,provider) VALUES(?,?,?,?)",
                       (credential_id, owner, domain, provider))
            db.execute("INSERT INTO credential_versions(id,credential_id,version,secret_json,key_fingerprint) VALUES(?,?,1,?,?)",
                       (version_id, credential_id, secret, sha256(secret.encode()).hexdigest()))
            db.execute("INSERT INTO credential_current_versions(credential_id,credential_version_id,revision) VALUES(?,?,1)",
                       (credential_id, version_id))
            db.execute("INSERT INTO provider_settings(owner_user_id,domain,provider,payload_json,credential_version_id,revision) "
                       "VALUES(?,?,?,?,?,4)", (owner, domain, provider, payload, version_id))
            if (domain, provider, model, address) in unfinished:
                preserved[domain, provider] = (payload, 4, version_id, version_id, secret)

    with StorageManager(root, "local") as migration:
        assert migration.prepare(initialize_database)["status"] == "awaiting_health"
        migration.before_start()
        migration.confirm_ready()
        assert migration.check()["status"] == "current"

    pending_sections = ("chat", "imageGen", "imageEdit")
    with closing(sqlite3.connect(database)) as db:
        raw, = db.execute("SELECT payload_json FROM app_settings WHERE owner_user_id=? AND domain='insight'", (owner,)).fetchone()
        settings = json.loads(raw)
        assert all(settings[section]["provider"] == SLOT for section in pending_sections)
        for (domain, provider), expected in preserved.items():
            assert db.execute(
                "SELECT p.payload_json,p.revision,p.credential_version_id,n.credential_version_id,v.secret_json "
                "FROM provider_settings p JOIN credential_versions v ON v.id=p.credential_version_id "
                "JOIN credential_current_versions n ON n.credential_id=v.credential_id "
                "WHERE p.owner_user_id=? AND p.domain=? AND p.provider=?", (owner, domain, provider),
            ).fetchone() == expected

    engine = create_sqlite_engine(database)
    try:
        document = SettingsRepository(engine).load(domains=("insight", "online_models"))
        sections = {row["domain"]: row["payload"] for row in document["settings"]}
        cards = {row["modelName"]: row for row in sections["online_models"]["models"]}
        assert all(model not in cards for _, _, model, _ in unfinished)
        insight = sections["insight"]
        assert all(REFERENCE not in insight[section] for section in pending_sections)
        for section, model, operation, address in (
            ("vlm", "configured-vision", "vision", ""),
            ("embedding", "configured-embedding", "embedding", "https://legacy.invalid/v1"),
        ):
            assert insight[section][REFERENCE] == cards[model]["id"]
            assert cards[model]["operation"] == operation
            assert cards[model]["connection"]["baseUrl"] == address
    finally:
        engine.dispose()


def test_atomic_upgrade_preserves_insight_images_and_vlm_reuse(root):
    from copy import deepcopy
    from uuid import uuid4

    from src.backend_v2.jobs.repository import JobItemSpec, JobQueueRepository, JobSpec
    from src.backend_v2.settings.resolver import SettingsResolver
    from src.backend_v2.settings.validation import insight_model_options
    from src.backend_v2.storage.database import create_sqlite_engine
    from src.backend_v2.storage.platform_repositories import SettingsRepository
    from src.backend_v2.storage.seeding import QUICK_WORKSPACE_BOOK_ID
    from src.storage_migrator.v3_5_7 import _insert_secret

    with StorageManager(root, "local", target="3.5.9") as migration:
        migration.prepare(initialize_database)
        migration.before_start()
        migration.confirm_ready()
    database = root / "saber.sqlite3"
    connection_id = str(uuid4())
    supplier = {"id": connection_id, "provider": "openai", "baseUrl": ""}
    vision_supplier = {**supplier, "id": str(uuid4())}
    image_card = {"id": str(uuid4()), "connection": supplier, "tags": ["imageGen"],
                  "modelName": "same-image-model", "extraBody": {}}
    vision_card = {**image_card, "id": str(uuid4()), "connection": vision_supplier,
                   "tags": ["vision"], "modelName": "vision-and-chat"}
    catalog = {"providerDefaults": {"openai": vision_supplier}, "models": [image_card, vision_card]}
    with closing(sqlite3.connect(database)) as db, db:
        owner, raw = db.execute("SELECT owner_user_id,payload_json FROM app_settings WHERE domain='insight'").fetchone()
        payload = json.loads(raw)
        payload.pop("imageEdit")
        payload.update(vlm={"provider": "openai"}, chat={"provider": "gemini", "useSameAsVlm": True},
                       imageGen={"provider": "openai"})
        db.execute("UPDATE app_settings SET payload_json=? WHERE domain='insight'", (json.dumps(payload),))
        book_payload = deepcopy(payload)
        # The 3.5.9 profile predates the single layer list.
        book_payload["analysis"]["batch"] = {
            "architecturePreset": "custom", "pagesPerBatch": 8, "contextBatchCount": 2,
            "customLayers": [
                {"name": "批量分析", "unitsPerGroup": 8, "alignToChapter": True},
                {"name": "阶段", "unitsPerGroup": 6, "alignToChapter": False},
                {"name": "全书总结", "unitsPerGroup": 0, "alignToChapter": False},
            ],
        }
        db.execute("INSERT INTO book_settings(book_id,domain,payload_json) VALUES(?,'insight',?)",
                   (QUICK_WORKSPACE_BOOK_ID, json.dumps(book_payload)))
        db.execute("UPDATE app_settings SET payload_json=? WHERE domain='online_models'", (json.dumps(catalog),))
        _insert_secret(db, owner, connection_id, json.dumps({"api_key": "fixture-image-key"}))
        _insert_secret(db, owner, vision_supplier["id"], json.dumps({"api_key": "fixture-vision-key"}))
        version_id, = db.execute(
            "SELECT v.credential_version_id FROM credential_current_versions v "
            "JOIN credentials c ON c.id=v.credential_id WHERE c.provider=?", (connection_id,),
        ).fetchone()
        for domain, card in (("insight_vlm", vision_card), ("insight_image_gen", image_card)):
            options = {**insight_model_options(domain), "onlineModelId": card["id"]}
            db.execute("INSERT INTO provider_settings(domain,provider,payload_json) VALUES(?,'openai',?)",
                       (domain, json.dumps(options)))

    old_engine = create_sqlite_engine(database)
    frozen_image = {"provider": "openai", "model_name": "old-task-model", "credentialVersionId": version_id}
    try:
        job_id, = JobQueueRepository(old_engine).create_batch(
            display_name="Legacy image task",
            specs=(JobSpec(
                kind="continuation", book_id=QUICK_WORKSPACE_BOOK_ID,
                config={"continuationAction": "images", "imageGen": frozen_image},
                items=(JobItemSpec(page_id=None, step_kinds=("continuation_generate_image",)),),
            ),),
        )["jobIds"]
    finally:
        old_engine.dispose()
    with StorageManager(root, "local") as migration:
        migration.prepare(initialize_database)
        migration.before_start()
        migration.confirm_ready()

    engine = create_sqlite_engine(database)
    try:
        config = SettingsResolver(engine).resolve_insight(book_id=QUICK_WORKSPACE_BOOK_ID, scope="book")
        assert config["analysis"]["pagesPerBatch"] == 8
        assert config["analysis"]["contextBatchCount"] == 2
        assert [layer["unitsPerGroup"] for layer in config["analysis"]["layers"]] == [8, 6, 0]
        assert config["chat"]["model_name"] == config["vlm"]["model_name"] == "vision-and-chat"
        assert config["imageGen"]["model_name"] == config["imageEdit"]["model_name"] == "same-image-model"
        repository = SettingsRepository(engine)
        for section, key in (("vlm", "fixture-vision-key"), ("chat", "fixture-vision-key"),
                             ("imageGen", "fixture-image-key"), ("imageEdit", "fixture-image-key")):
            assert repository.resolve_secret(config[section]["credentialVersionId"]) == {"api_key": key}
        document = repository.load(domains=("insight", "online_models"), book_id=QUICK_WORKSPACE_BOOK_ID)
        cli = next(row["payload"] for row in document["settings"] if row["domain"] == "online_models")
        book = document["bookSettings"][0]["payload"]
        operations = {card["id"]: card["operation"] for card in cli["models"]}
        assert operations[book["imageGen"]["onlineModelId"]] == "textToImage"
        assert operations[book["imageEdit"]["onlineModelId"]] == "imageToImage"
        with closing(sqlite3.connect(database)) as db:
            raw, = db.execute("SELECT config_json FROM jobs WHERE id=?", (job_id,)).fetchone()
            config = json.loads(raw)
            assert config["imageGen"] == config["imageEdit"] == frozen_image
            assert dict(db.execute(
                "SELECT role,credential_version_id FROM job_credential_snapshots WHERE job_id=?", (job_id,),
            )) == {"imageGen": version_id, "imageEdit": version_id}
    finally:
        engine.dispose()


def test_atomic_upgrade_keeps_workflow_bindings_for_independent_cards(root):
    from functools import reduce
    from operator import getitem
    from uuid import uuid4

    from src.backend_v2.browser_extension.dom_agent import BrowserDomAgentProviderResolver
    from src.backend_v2.content.repository import ContentRepository
    from src.backend_v2.font_matching.jobs import FontMatching
    from src.backend_v2.runtime_profile import resolve_runtime_profile
    from src.backend_v2.settings.resolver import SettingsResolver
    from src.backend_v2.settings.validation import model_option_defaults
    from src.backend_v2.storage.database import create_sqlite_engine
    from src.backend_v2.storage.defaults import default_translation_settings
    from src.backend_v2.storage.platform_repositories import SettingsRepository
    from src.backend_v2.storage.seeding import QUICK_WORKSPACE_BOOK_ID, QUICK_WORKSPACE_CHAPTER_ID
    from src.storage_migrator.v3_5_7 import _insert_secret

    with StorageManager(root, "local", target="3.5.9") as migration:
        migration.prepare(initialize_database)
        migration.before_start()
        migration.confirm_ready()
    database = root / "saber.sqlite3"
    round_id = str(uuid4())
    proofreading_role = f"proofreading_{round_id}"
    bindings = [
        ("translation", ("translation",), "translation", "text", "text"),
        ("translation", ("hqTranslation",), "hq", "vision", "vision"),
        ("translation", ("aiVisionOcr",), "ai_vision_ocr", "vision", "vision"),
        ("translation", ("baiduOcr",), "ocr", "vision", "ocr"),
        ("translation", ("proofreading", "rounds", 0), proofreading_role, "vision", "vision"),
        ("translation", ("pluginAgent",), "plugin_agent", "text", "text"),
        ("insight", ("embedding",), "insight_embedding", "embedding", "embedding"),
        ("insight", ("reranker",), "insight_reranker", "rerank", "rerank"),
        ("web_import", ("agent",), "web_import_agent", "tools", "tools"),
        ("font_matching", (), "font_matching", "decision", "decision"),
        ("browser_extension:browser_dom_agent", (), "browser_extension:browser_dom_agent", "text", "text"),
    ]
    expected = {}
    cards = []
    with closing(sqlite3.connect(database)) as db, db:
        owner = db.execute("SELECT owner_user_id FROM app_settings LIMIT 1").fetchone()[0]
        settings = {domain: json.loads(raw) for domain, raw in db.execute(
            "SELECT domain,payload_json FROM app_settings WHERE owner_user_id=?", (owner,),
        )}
        settings["translation"]["ocrEngine"] = "ai_vision"
        settings["translation"]["proofreading"] = {
            "enabled": True, "rounds": [{"id": round_id, "name": "校对一轮", "provider": "custom"}],
        }
        for domain, path, role, old_tag, operation in bindings:
            payload = settings.setdefault(domain, {})
            selector = reduce(getitem, path, payload)
            supplier, provider, model = {
                "ocr": ("baidu_ocr", "baidu", "high_precision"),
                "font_matching": ("openai_decisions", "openai", "gpt-6-luna"),
                "insight_embedding": ("deepseek", "deepseek", "legacy-gateway-embedding"),
                "insight_reranker": ("volcano", "volcano", "legacy-gateway-reranker"),
            }.get(role, ("custom", "custom", f"legacy-{role}"))
            selector["provider"] = provider
            service = {"id": str(uuid4()), "provider": supplier,
                       "baseUrl": "https://legacy.invalid/v1" if supplier in {"custom", "deepseek", "volcano"} else ""}
            role_options = model_option_defaults(role.removeprefix("browser_extension:"))
            if role == proofreading_role:
                defaults = default_translation_settings()["hqTranslation"]
                role_options = {key: defaults[key] for key in ("openaiOptions", "batchSize", "prompt")}
            card = {"id": str(uuid4()), "connection": service, "modelName": model, "tags": [old_tag], "extraBody": {}}
            cards.append(card)
            db.execute("INSERT INTO provider_settings(domain,provider,payload_json) VALUES(?,?,?)",
                       (role, provider, json.dumps({**role_options, "onlineModelId": card["id"]})))
            secret = {"api_key": f"fixture-key-{role}"} if role != "ocr" else {
                "baidu_api_key": "fixture-baidu-key", "baidu_secret_key": "fixture-baidu-secret",
            }
            _insert_secret(db, owner, service["id"], json.dumps(secret))
            expected[role] = card["id"], model, operation, secret
        for domain in {row[0] for row in bindings}:
            db.execute(
                "INSERT INTO app_settings(owner_user_id,domain,payload_json) VALUES(?,?,?) "
                "ON CONFLICT(owner_user_id,domain) DO UPDATE SET payload_json=excluded.payload_json",
                (owner, domain, json.dumps(settings[domain])),
            )
        prefills = {"custom": cards[-1]["connection"]}
        unsupported_id = str(uuid4())
        cards.append({
            "id": unsupported_id, "connection": {"id": str(uuid4()), "provider": "deepseek", "baseUrl": ""},
            "modelName": "unsupported-native-reranker", "tags": ["rerank"], "extraBody": {},
        })
        db.execute("INSERT INTO provider_settings(domain,provider,payload_json) VALUES(?,?,?)", (
            "insight_reranker", "deepseek", json.dumps({**model_option_defaults("insight_reranker"), "onlineModelId": unsupported_id}),
        ))
        db.execute("UPDATE app_settings SET payload_json=? WHERE owner_user_id=? AND domain='online_models'",
                   (json.dumps({"providerDefaults": prefills, "models": cards}), owner))

    with StorageManager(root, "local") as migration:
        assert migration.prepare(initialize_database)["status"] == "awaiting_health"
        migration.before_start()
        migration.confirm_ready()

    engine = create_sqlite_engine(database)
    try:
        repository = SettingsRepository(engine)
        global_document = repository.load(domains=("translation", "insight", "online_models", "web_import", "font_matching"))
        extension_document = SettingsRepository(engine, browser_extension=True).load(domains=("browser_dom_agent",))
        presented = {row["domain"]: row["payload"] for row in [
            *global_document["settings"], *extension_document["settings"],
        ]}
        operations = {card["id"]: card["operation"] for card in presented["online_models"]["models"]}
        assert unsupported_id not in operations
        for domain, path, role, _, _ in bindings:
            payload = presented[domain.removeprefix("browser_extension:")]
            selected = reduce(getitem, path, payload)
            card_id, _, operation, _ = expected[role]
            assert selected["onlineModelId"] == card_id
            assert operations[card_id] == operation

        resolver = SettingsResolver(engine)
        command = {"mode": "standard", "executionMode": "sequential", "skipCompleted": False}
        translation = resolver.resolve_translation(chapter_id=QUICK_WORKSPACE_CHAPTER_ID, command=command)
        hq = resolver.resolve_translation(
            chapter_id=QUICK_WORKSPACE_CHAPTER_ID, command={**command, "mode": "hq"},
        )
        proofread = resolver.resolve_translation(
            chapter_id=QUICK_WORKSPACE_CHAPTER_ID, command={**command, "mode": "proofread"},
        )
        insight = resolver.resolve_insight(book_id=QUICK_WORKSPACE_BOOK_ID, scope="full")
        assert insight["embedding"]["provider"] == "custom"
        assert insight["reranker"]["provider"] == "custom"
        agent = resolver.resolve_web_import(source_url="https://example.invalid/")["agent"]
        font = FontMatching(engine, root, resolve_runtime_profile("local")).configuration()
        for role, config in (
            ("translation", translation["translation"]), ("hq", hq["translation"]),
            ("ai_vision_ocr", {**translation["ocr"], "model_name": translation["ocr"]["ai_vision_model_name"]}),
            (proofreading_role, proofread["translation"]),
            ("insight_embedding", insight["embedding"]), ("insight_reranker", insight["reranker"]),
            ("web_import_agent", agent),
            ("font_matching", {**font, "model_name": font["model"]}),
        ):
            _, model, _, secret = expected[role]
            assert config["model_name"] == model
            assert repository.resolve_secret(config["credentialVersionId"]) == secret
        _, model, _, secret = expected["browser_extension:browser_dom_agent"]
        extension = BrowserDomAgentProviderResolver(engine).runtime_config()
        assert (extension["model_name"], extension["api_key"]) == (model, secret["api_key"])

        with closing(sqlite3.connect(database)) as db:
            revision, = db.execute(
                "SELECT settings_memory_revision FROM chapters WHERE id=?", (QUICK_WORKSPACE_CHAPTER_ID,),
            ).fetchone()
            for role, (card_id, _, _, _) in expected.items():
                raw, credential = db.execute(
                    "SELECT payload_json,credential_version_id FROM provider_settings WHERE domain=? AND provider=?",
                    (role, card_id),
                ).fetchone()
                assert not {"onlineModelId", "modelName", "customBaseUrl", "version"} & json.loads(raw).keys()
                assert credential is None
        ContentRepository(engine).update_chapter_settings_memory(
            chapter_id=QUICK_WORKSPACE_CHAPTER_ID, base_revision=revision, payload={"ocrEngine": "baidu_ocr"},
        )
        ocr = resolver.resolve_translation(chapter_id=QUICK_WORKSPACE_CHAPTER_ID, command=command)["ocr"]
        assert ocr["baidu_version"] == "high_precision"
        assert repository.resolve_secret(ocr["credentialVersionId"]) == expected["ocr"][3]
    finally:
        engine.dispose()


def test_empty_check_does_not_create_directories(tmp_path):
    root = tmp_path / "new"
    assert StorageManager(root, "local").check()["status"] == "new"
    assert not root.exists() and not control_root(root).exists()
    root.mkdir()
    (root / "launcher-settings.json").write_text("{}")
    with pytest.raises(StorageError, match="旧数据"):
        StorageManager(root, "local").check()
    assert not (root / "saber.sqlite3").exists()


def test_unversioned_database_is_never_stamped(root):
    with closing(sqlite3.connect(root / "saber.sqlite3")) as db, db:
        db.execute("ALTER TABLE schema_metadata DROP COLUMN storage_version")
    before = (root / "saber.sqlite3").read_bytes()
    with StorageManager(root, "local") as migration:
        with pytest.raises(StorageError, match="无版本"):
            migration.prepare(initialize_database)
    assert (root / "saber.sqlite3").read_bytes() == before


def test_profile_schema_and_json_rejected(root):
    with pytest.raises(StorageError, match="模式"):
        StorageManager(root, "public").check()
    with closing(sqlite3.connect(root / "saber.sqlite3")) as db, db:
        db.execute("UPDATE app_settings SET payload_json='broken'")
    with pytest.raises(StorageError, match="JSON"):
        StorageManager(root, "local").check()
    with closing(sqlite3.connect(root / "saber.sqlite3")) as db, db:
        db.execute("DROP INDEX ix_process_epochs_role_status")
    with pytest.raises(StorageError, match="结构不匹配"):
        schema_smoke_test(root / "saber.sqlite3")


def test_351_upgrade_to_352_preserves_data_without_backup(root):
    assert contract_sql("3.5.1") == contract_sql("3.5.2")
    with closing(sqlite3.connect(root / "saber.sqlite3")) as db:
        before = list(db.iterdump())
    saved = (root / "objects" / "saved.txt").read_bytes()
    with StorageManager(root, "local", target="3.5.2") as migration:
        assert migration.check()["status"] == "upgrade_required"
        assert migration.prepare(initialize_database)["status"] == "updated"
        assert read_identity(root)[0] == "3.5.2"
        assert not list(migration._operations())
        assert business_ready(root)
        assert migration.check()["status"] == "current"
    with closing(sqlite3.connect(root / "saber.sqlite3")) as db:
        after = list(db.iterdump())
    assert [line for line in before if not line.startswith('INSERT INTO "schema_metadata"')] == [
        line for line in after if not line.startswith('INSERT INTO "schema_metadata"')
    ]
    assert (root / "objects" / "saved.txt").read_bytes() == saved


def test_noop_chain_preserves_files_and_does_not_backup(root):
    before = (root / "objects" / "saved.txt").read_bytes()
    steps = (Migration("3.5.1", "3.6.0"), Migration("3.6.0", "3.6.1"))
    with StorageManager(root, "local", target="3.6.1", steps=steps, sql_for=lambda _: contract_sql("3.5.1")) as migration:
        assert migration.prepare(initialize_database)["status"] == "updated"
        assert read_identity(root)[0] == "3.6.1"
        assert not list(migration._operations())
        assert business_ready(root)
    assert (root / "objects" / "saved.txt").read_bytes() == before


def test_noop_failure_keeps_version(root):
    def fail(_):
        raise StorageError("bad target")
    with StorageManager(root, "local", target="3.6.0", steps=(Migration("3.5.1", "3.6.0", validate=fail),), sql_for=lambda _: contract_sql("3.5.1")) as migration:
        with pytest.raises(StorageError, match="bad target"):
            migration.prepare(initialize_database)
    assert read_identity(root)[0] == "3.5.1"


def test_real_upgrade_commit_cleanup_and_user_backup(root):
    user_backup = root.parent / "my-backup"
    user_backup.mkdir()
    (user_backup / "keep").write_text("user backup")
    asset = root / "objects" / "asset.bin"
    asset.write_bytes(b"saved asset")
    with closing(sqlite3.connect(root / "saber.sqlite3")) as db, db:
        db.execute("INSERT INTO assets(id, relative_path, mime_type, checksum, byte_size) VALUES (?, ?, ?, ?, ?)",
                   ("fixture", "objects/asset.bin", "application/octet-stream", file_hash(asset), asset.stat().st_size))
    updates = []
    with manager(root, progress=updates.append) as migration:
        assert migration.prepare(initialize_database)["status"] == "awaiting_health"
        for message in ("正在复制并校验数据文件", "正在校验存储 3.6.0（1/1） · 资源文件"):
            values = [update.percent for update in updates if update.message == message and update.percent is not None]
            assert values == sorted(set(values)) and values[0] == 0 and values[-1] == 100
        assert any(update.message == "正在备份数据库" and update.percent == 100 for update in updates)
        assert updates[-1].message == "数据已转换，等待后端启动验收"
        op, state = list(migration._operations())[0]
        assert read_identity(op / "backup")[0] == "3.5.1"
        assert read_identity(root)[0] == "3.6.0"
        assert not business_ready(root)
        with pytest.raises(StorageError, match="尚未开始"):
            migration.confirm_ready()
        assert (op / "backup").exists() and not business_ready(root)
        migration.before_start()
        assert not business_ready(root)
        assert migration.confirm_ready() == []
        assert business_ready(root)
        assert not (op / "backup").exists()
        assert not (root / OWNER_FILE).exists()
        assert (root / "objects" / "saved.txt").read_text(encoding="utf-8") == "已转换的成果"
        assert list(migration._operations())[0][1]["stage"] == "cleaned"
        assert updates[-2].message == "正在清理存储升级备份"
        assert updates[-1].message == "存储升级已完成"
    assert (user_backup / "keep").exists()


class PowerLoss(BaseException):
    pass


@pytest.mark.parametrize("stage", ["copying", "converting", "validated", "old_moved", "installed", "starting", "committed"])
def test_recovery_at_persisted_boundaries(root, stage):
    def crash(current):
        if current == stage:
            raise PowerLoss()
    with pytest.raises(PowerLoss), manager(root, failpoint=crash) as migration:
        migration.prepare(initialize_database)
        migration.before_start()
        migration.confirm_ready()
    with manager(root) as recovered:
        if stage in {"installed", "committed"}:
            recovered.prepare(initialize_database)
            recovered.before_start()
            recovered.confirm_ready()
            assert read_identity(root)[0] == "3.6.0"
        else:
            with pytest.raises(StorageError, match="已恢复旧数据"):
                recovered.prepare(initialize_database)
            assert read_identity(root)[0] == "3.5.1"
            assert (root / "objects" / "saved.txt").read_text(encoding="utf-8") == "用户已保存的成果"


def test_startup_failure_rolls_back(root):
    updates = []
    with manager(root, progress=updates.append) as migration:
        migration.prepare(initialize_database)
        migration.before_start()
        migration.startup_failed()
        assert migration.rolled_back
        assert read_identity(root)[0] == "3.5.1"
        assert business_ready(root)
        assert updates[-1].message == "已恢复原数据"
        assert not any(update.message == "存储升级已完成" for update in updates)


@pytest.mark.parametrize("stage", ["installed", "starting"])
@pytest.mark.parametrize("outcome", ["commit", "rollback"])
def test_desktop_settings_during_upgrade_and_after_commit_or_rollback(root, monkeypatch, stage, outcome):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QApplication
    from src.backend_v2.desktop.entrypoint import DesktopController
    from src.backend_v2.desktop.settings import DesktopSettings, DesktopSettingsStore

    application = QApplication.instance() or QApplication([])
    assets = Path(__file__).resolve().parents[2] / "src/backend_v2/desktop/assets"
    store = DesktopSettingsStore(root)
    store.save(DesktopSettings(port=60357, open_browser_on_start=False))
    original_bytes = store.path.read_bytes()
    controllers = []

    with manager(root) as migration:
        assert migration.prepare(initialize_database)["status"] == "awaiting_health"
        if stage == "starting":
            migration.before_start()
        assert not business_ready(root)

        def open_controller():
            controller = DesktopController(
                application, data_root=root, settings_store=store, settings=store.load(),
                native_icon_path=assets / "app-icon.ico", brand_logo_path=assets / "app-icon.png",
                storage_manager=migration,
            )
            controllers.append(controller)
            controller.show()
            application.processEvents()
            return controller

        try:
            controller = open_controller()
            page = controller.window.settings
            assert controller.pet.isVisible()
            page.pet_enabled.click()
            assert not controller.pet.isVisible()
            assert not store.load().pet_enabled

            page.pet_top.click()
            assert not controller.pet.always_on_top
            assert not controller.pet.windowFlags() & Qt.WindowType.WindowStaysOnTopHint
            assert not store.load().pet_always_on_top
            for percent in (100, 125, 150, 75, 150):
                page.pet_scale.setCurrentText(f"{percent}%")
                assert controller.pet.scale_percent == store.load().pet_scale_percent == percent
                assert (controller.pet.width(), controller.pet.height()) == (
                    round(192 * percent / 100), round(208 * percent / 100),
                )
            page.pet_enabled.click()
            assert controller.pet.isVisible()
            assert store.load().pet_enabled
            page.pet_enabled.click()
            page.port.setValue(60358)
            controller._save_pet_position("test-screen", 0.25, 0.75)
            saved = store.load()
            assert saved == controller.settings
            assert saved.port == 60358
            assert (saved.pet_screen_name, saved.pet_position_x, saved.pet_position_y) == (
                "test-screen", 0.25, 0.75,
            )
            assert page.auto_save_status.text() == "已自动保存"
            assert not business_ready(root)

            if stage == "installed":
                migration.before_start()
            if outcome == "commit":
                assert migration.confirm_ready() == []
                assert business_ready(root)
                assert store.load() == saved
                reopened = open_controller()
                assert reopened.settings == saved
                assert not reopened.pet.isVisible()
                assert not reopened.window.settings.pet_enabled.isChecked()
                assert not reopened.pet.always_on_top
                assert reopened.pet.scale_percent == 150
                assert reopened._status.state.value == "stopped"
            else:
                migration.startup_failed()
                assert migration.rolled_back
                assert store.path.read_bytes() == original_bytes
                page.pet_enabled.click()
                page.pet_scale.setCurrentText("100%")
                controller._save_pet_position("discarded-screen", 0.5, 0.5)
                assert not controller._store_settings(controller.settings, show_error=False)
                assert store.path.read_bytes() == original_bytes
                assert controller.settings == saved
                assert not controller.pet.isVisible()
                assert controller.pet.scale_percent == 150
        finally:
            for controller in controllers:
                controller._pet_timer.stop()
                controller.tasks.stop()
                controller.tray.hide()
                controller.pet.close()
                controller.window.allow_close()
                controller.deleteLater()
            application.processEvents()


def test_cleanup_failure_persists_and_next_start_retries(root, monkeypatch):
    with manager(root) as migration:
        migration.prepare(initialize_database)
        migration.before_start()
        with monkeypatch.context() as patch:
            patch.setattr(migration, "_remove", lambda *_: (_ for _ in ()).throw(PermissionError("busy")))
            assert len(migration.confirm_ready()) == 1
        op, state = list(migration._operations())[0]
        assert state["stage"] == "committed" and state["cleanup_error"] == "busy"
        assert business_ready(root)
    with manager(root) as migration:
        migration.prepare(initialize_database)
        migration.before_start()
        assert migration.confirm_ready() == []
        assert not (op / "backup").exists()
        assert read_identity(root)[0] == "3.6.0"


def test_lock_outside_root_and_live_process_protection(root):
    with DataRootLock(root):
        with pytest.raises(DataRootAlreadyLocked):
            with DataRootLock(root):
                pass
    with registered_process(root, "worker"):
        with pytest.raises(StorageError, match="尚未退出"):
            wait_for_children(root, timeout=0)


@pytest.mark.parametrize("state", ["reused", "exited", "alive", "access_denied"])
def test_child_identity_uses_creation_time_without_reading_command_line(tmp_path, monkeypatch, state):
    root = tmp_path / "data"
    marker = control_root(root) / "processes" / "api-123.json"
    marker.parent.mkdir(parents=True)
    atomic_json(marker, {"data_root": str(root.resolve()), "pid": 123, "created_at": 1.0, "role": "api"})

    class Process:
        def __init__(self, pid):
            assert pid == 123
            if state == "exited":
                raise psutil.NoSuchProcess(pid)

        def create_time(self):
            if state == "access_denied":
                raise psutil.AccessDenied(123)
            return 2.0 if state == "reused" else 1.0

        def cmdline(self):
            raise AssertionError("Command-line permissions must not decide process identity")

        def is_running(self):
            return True

    monkeypatch.setattr("src.storage_migrator.control.psutil.Process", Process)
    if state in {"alive", "access_denied"}:
        message = "尚未退出" if state == "alive" else "进程信息访问受限"
        with pytest.raises(StorageError, match=message):
            wait_for_children(root, timeout=0)
        assert marker.exists()
    else:
        wait_for_children(root, timeout=0)
        assert not marker.exists()


def test_api_gate_allows_only_health(root):
    with closing(sqlite3.connect(root / "saber.sqlite3")) as db, db:
        db.execute("UPDATE schema_metadata SET storage_version=?", (STORAGE_VERSION,))
    from src.backend_v2.api.app import ApiSettings, create_api_app
    from src.backend_v2.runtime_identity import RuntimeIdentity
    from src.backend_v2.storage.database import create_sqlite_engine
    engine = create_sqlite_engine(root / "saber.sqlite3")
    app = create_api_app(ApiSettings(root, RuntimeIdentity("test", "token", True), engine))
    try:
        control_root(root).mkdir()
        atomic_json(control_root(root) / "upgrade-pending.json", {"id": "test"})
        with app.test_client() as client:
            health = client.get("/api/v2/health")
            assert health.status_code == 200 and health.json["storageVersion"] == STORAGE_VERSION
            assert client.get("/api/v2/jobs").status_code == 503
    finally:
        app.extensions["saber_v2_runtime"].close()
        engine.dispose()


def test_real_conversion_ends_unfinished_graph_preserves_completed_items(root):
    progress = {"jobStatus": "queued", "executionMode": "sequential", "pools": [],
                "totalItems": 2, "completedItems": 1, "failedItems": 0, "skippedItems": 0, "cancelledItems": 0}
    with closing(sqlite3.connect(root / "saber.sqlite3")) as db, db:
        db.execute("INSERT INTO jobs(id,kind,status,config_json,latest_progress_json) VALUES ('job','translation','queued','{}',?)", (json.dumps(progress),))
        db.execute("INSERT INTO job_items(id,job_id,ordinal,status,result_json) VALUES ('saved','job',1,'completed','{\"text\":\"saved translation\"}')")
        db.execute("INSERT INTO job_items(id,job_id,ordinal,status) VALUES ('pending','job',2,'pending')")
        db.execute("INSERT INTO job_steps(id,job_item_id,ordinal,kind,status,checkpoint_json) VALUES ('step','pending',1,'ocr','pending','{}')")
    with manager(root) as migration:
        migration.prepare(initialize_database)
        with closing(sqlite3.connect(root / "saber.sqlite3")) as db:
            status, encoded = db.execute("SELECT status,latest_progress_json FROM jobs WHERE id='job'").fetchone()
            assert status == "failed" and json.loads(encoded)["failedItems"] == 1
            assert db.execute("SELECT result_json FROM job_items WHERE id='saved'").fetchone()[0] == '{"text":"saved translation"}'
            assert db.execute("SELECT status,checkpoint_json FROM job_steps").fetchone() == ("failed", None)
            assert "STORAGE_UPGRADE_INTERRUPTED" in db.execute("SELECT error_json FROM job_steps").fetchone()[0]


@pytest.mark.parametrize("after_install", [False, True])
def test_crash_between_directory_rename_and_journal_write(root, monkeypatch, after_install):
    import src.storage_migrator.runner as runner
    original = runner.os.replace
    def rename(source, target):
        original(source, target)
        if (Path(source).name == "work" if after_install else Path(source) == root):
            raise PowerLoss()
    with pytest.raises(PowerLoss), manager(root) as migration, monkeypatch.context() as patch:
        patch.setattr(runner.os, "replace", rename)
        migration.prepare(initialize_database)
    with manager(root) as migration:
        with pytest.raises(StorageError, match="已恢复旧数据"):
            migration.prepare(initialize_database)
    assert read_identity(root)[0] == "3.5.1"


def test_insufficient_space_and_failed_target_leave_original(root, monkeypatch):
    import src.storage_migrator.runner as runner
    from types import SimpleNamespace
    with manager(root) as migration, monkeypatch.context() as patch:
        patch.setattr(runner.shutil, "disk_usage", lambda _: SimpleNamespace(free=0))
        with pytest.raises(StorageError, match="空间不足"):
            migration.prepare(initialize_database)
    assert read_identity(root)[0] == "3.5.1"
    with manager(root) as migration:
        migration.sql_for = lambda _: contract_sql("3.5.1")
        with pytest.raises(StorageError, match="结构不匹配"):
            migration.prepare(initialize_database)
    assert read_identity(root)[0] == "3.5.1"


def test_unknown_backup_marker_never_deleted(root):
    with manager(root) as migration:
        migration.prepare(initialize_database)
        op, _ = list(migration._operations())[0]
        (op / "backup" / OWNER_FILE).write_text('{}')
        migration.before_start()
        assert migration.confirm_ready()
        assert (op / "backup" / "saber.sqlite3").exists()
        assert read_identity(root)[0] == "3.6.0"


def test_business_process_imports_no_historical_steps():
    result = subprocess.run([sys.executable, "-c", "import src.backend_v2.storage.startup; import sys; assert 'src.storage_migrator.registry' not in sys.modules; assert 'src.storage_migrator.v3_5_0' not in sys.modules"], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_launcher_setup_failure_restores_candidate(root, monkeypatch):
    from src.backend_v2.launcher import entrypoint
    with manager(root) as migration:
        migration.prepare(initialize_database)
        monkeypatch.setattr(entrypoint, "create_sqlite_engine", lambda _: (_ for _ in ()).throw(OSError("open failed")))
        supervisor = entrypoint.LauncherSupervisor(entrypoint.LauncherConfig(root, host="127.0.0.1", port=5000), storage_manager=migration)
        with pytest.raises(OSError, match="open failed"):
            supervisor.run()
        assert migration.rolled_back and read_identity(root)[0] == "3.5.1"


def test_real_launcher_confirms_candidate_and_cleans_backup(root):
    import socket
    import threading
    from src.backend_v2.launcher.entrypoint import LauncherConfig, LauncherState, LauncherSupervisor
    from src.storage_migrator.v3_5_0 import stop_unfinished
    with closing(sqlite3.connect(root / "saber.sqlite3")) as db, db:
        db.execute("UPDATE schema_metadata SET storage_version='3.4.9'")
        db.execute("ALTER TABLE app_settings ADD COLUMN old_fixture_column TEXT")
    def fixture_sql(version):
        return contract_sql("3.5.1" if version == "3.4.9" else STORAGE_VERSION) + ("\nALTER TABLE app_settings ADD COLUMN old_fixture_column TEXT;" if version == "3.4.9" else "")
    def fixture_convert(work):
        with closing(sqlite3.connect(work / "saber.sqlite3")) as db, db:
            db.execute("ALTER TABLE app_settings DROP COLUMN old_fixture_column")
        from src.storage_migrator.v3_5_3 import convert as add_user_masks
        from src.storage_migrator.v3_5_4 import convert as add_editor_documents
        from src.storage_migrator.v3_5_5 import convert as add_manual_marker
        from src.storage_migrator.v3_5_6 import convert as add_font_matching
        add_user_masks(work)
        add_editor_documents(work)
        add_manual_marker(work)
        add_font_matching(work)
        from src.storage_migrator.v3_5_9 import convert as add_upscale_assets
        add_upscale_assets(work)
        from src.storage_migrator.v3_5_11 import convert as add_reading_order
        add_reading_order(work)
        from src.storage_migrator.v3_5_12 import convert as add_continuation_episodes
        add_continuation_episodes(work)
        from src.storage_migrator.v3_5_13 import convert as add_continuation_production
        add_continuation_production(work)
    ready = threading.Event()
    errors = []
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    with StorageManager(root, "local", steps=(Migration("3.4.9", STORAGE_VERSION, fixture_convert),), sql_for=fixture_sql, preparers={"3.4.9": stop_unfinished}) as migration:
        supervisor = LauncherSupervisor(LauncherConfig(root, host="127.0.0.1", port=port, open_browser=False), storage_manager=migration,
            status_callback=lambda status: ready.set() if status.state == LauncherState.RUNNING else None)
        def run():
            try:
                supervisor.run()
            except BaseException as error:
                errors.append(error)
                ready.set()
        thread = threading.Thread(target=run, daemon=True)
        thread.start()
        try:
            assert ready.wait(40), "candidate did not become healthy"
            assert not errors, errors
            assert business_ready(root)
            op, state = list(migration._operations())[0]
            assert state["stage"] == "cleaned" and not (op / "backup").exists()
            assert read_identity(root)[0] == STORAGE_VERSION
        finally:
            supervisor.request_stop()
            thread.join(40)
            assert not thread.is_alive()


def test_installed_candidate_corruption_rolls_back_on_next_prepare(root):
    with manager(root) as migration:
        migration.prepare(initialize_database)
    with closing(sqlite3.connect(root / "saber.sqlite3")) as db, db:
        db.execute("DROP INDEX ix_process_epochs_role_status")
    with manager(root) as migration:
        with pytest.raises(StorageError, match="结构不匹配"):
            migration.prepare(initialize_database)
        assert migration.rolled_back
        assert read_identity(root)[0] == "3.5.1"
        with closing(sqlite3.connect(root / "saber.sqlite3")) as db:
            validate_schema(db, contract_sql("3.5.1"))


def test_desktop_setup_error_before_backend_restores_installed_data(root):
    with manager(root) as migration:
        with pytest.raises(ValueError, match="desktop"), migration.startup_guard():
            migration.prepare(initialize_database)
            raise ValueError("desktop settings construction failed")
        assert read_identity(root)[0] == "3.5.1"


@pytest.mark.parametrize("filename", [OWNER_FILE, "upgrade-pending.json"])
def test_post_commit_marker_cleanup_denied_does_not_block_business(root, monkeypatch, filename):
    original = Path.unlink
    def denied(path, *args, **kwargs):
        if path.name == filename:
            raise PermissionError("Windows handle held")
        return original(path, *args, **kwargs)
    with manager(root) as migration:
        migration.prepare(initialize_database)
        migration.before_start()
        with monkeypatch.context() as patch:
            patch.setattr(Path, "unlink", denied)
            assert migration.confirm_ready()
            assert business_ready(root)
            migration.startup_failed()
            assert read_identity(root)[0] == "3.6.0"
        assert migration.confirm_ready() == []
        assert list(migration._operations())[0][1]["stage"] == "cleaned"


def test_lost_operation_journal_never_initializes_empty_root(root):
    def crash(stage):
        if stage == "old_moved":
            raise PowerLoss()
    with pytest.raises(PowerLoss), manager(root, failpoint=crash) as migration:
        migration.prepare(initialize_database)
    op = next((control_root(root) / "operations").iterdir())
    (op / "state.json").unlink()
    with manager(root) as migration:
        with pytest.raises(StorageError, match="记录缺失"):
            migration.prepare(initialize_database)
    assert not root.exists()
    assert read_identity(op / "backup")[0] == "3.5.1"


def test_orphan_pending_gate_never_initializes_empty_root(tmp_path):
    root = tmp_path / "absent"
    with StorageManager(root, "local") as migration:
        atomic_json(migration.pending, {"id": "unregistered"})
        with pytest.raises(StorageError, match="缺少对应恢复记录"):
            migration.prepare(initialize_database)
    assert not root.exists()


def test_pending_candidate_profile_mismatch_is_readonly(root):
    with manager(root) as migration:
        migration.prepare(initialize_database)
    with StorageManager(root, "public") as migration:
        with pytest.raises(StorageError, match="模式"):
            migration.prepare(initialize_database)
    assert read_identity(root) == ("3.6.0", "local")


def test_release_registers_complete_fixed_contracts():
    from src.storage_migrator.registry import MIGRATIONS, SOURCE_PREPARERS, VERSION_VALIDATORS
    versions = {"3.5.0", STORAGE_VERSION} | {step.source for step in MIGRATIONS} | {step.target for step in MIGRATIONS}
    for version in versions:
        assert parse_version(version) <= parse_version(STORAGE_VERSION)
        migration_chain(version, STORAGE_VERSION, MIGRATIONS)
        assert contract_sql(version)
        assert version in SOURCE_PREPARERS
        assert version in VERSION_VALIDATORS


def test_current_desktop_json_is_validated_before_loading_ui(root):
    path = root / "launcher-settings.json"
    path.write_text('{"server": {}}')
    with pytest.raises(StorageError, match="桌面设置"):
        StorageManager(root, "local").check()
    assert path.read_text() == '{"server": {}}'


def test_missing_ready_vector_collection_is_rejected(root):
    from src.storage_migrator.v3_5_0 import validate
    with closing(sqlite3.connect(root / "saber.sqlite3")) as db, db:
        book = db.execute("SELECT id FROM books LIMIT 1").fetchone()[0]
        db.execute("INSERT INTO vector_generations(id,book_id,generation,status,dependency_fingerprint) VALUES ('vector',?,1,'ready',?)", (book, '0'*64))
        with pytest.raises(StorageError, match="Chroma"):
            validate(db, root=root, files=True)


def test_real_upgrade_converges_rendering_page_projection(root):
    from src.storage_migrator.v3_5_0 import stop_unfinished
    with closing(sqlite3.connect(root / "saber.sqlite3")) as db, db:
        chapter = db.execute("SELECT id FROM chapters LIMIT 1").fetchone()[0]
        db.execute("INSERT INTO pages(id,chapter_id,ordinal,logical_source_path,render_status) VALUES ('rendering-page',?,1,'render-test.png','rendering')", (chapter,))
    stop_unfinished(root)
    with closing(sqlite3.connect(root / "saber.sqlite3")) as db:
        assert db.execute("SELECT render_status FROM pages WHERE id='rendering-page'").fetchone()[0] == 'render_failed'


@pytest.mark.skipif(sys.platform != 'win32', reason='Actual Windows file-sharing behavior')
def test_real_windows_open_backup_file_retries_cleanup(root):
    with manager(root) as migration:
        migration.prepare(initialize_database)
        migration.before_start()
        op, _ = list(migration._operations())[0]
        with (op / 'backup' / 'objects' / 'saved.txt').open('rb'):
            assert migration.confirm_ready()
            assert business_ready(root)
            assert list(migration._operations())[0][1]['stage'] == 'committed'
        assert migration.confirm_ready() == []
        assert not (op / 'backup').exists()


def test_mixed_chain_uses_one_copy_and_orders_version_markers(root):
    def second_step(work):
        assert read_identity(work)[0] == '3.6.0'
        convert(work)
    steps = (Migration('3.5.1', '3.6.0'), Migration('3.6.0', '3.6.1', second_step))
    with StorageManager(root, 'local', target='3.6.1', steps=steps,
                        sql_for=lambda v: sql_for('3.5.1' if v == '3.6.0' else v)) as migration:
        migration.prepare(initialize_database)
        operations = list(migration._operations())
        assert len(operations) == 1
        assert read_identity(operations[0][0] / 'backup')[0] == '3.5.1'
        assert read_identity(root)[0] == '3.6.1'


@pytest.mark.skipif(sys.platform != 'win32', reason='Windows extended filesystem paths')
@pytest.mark.parametrize('rollback', [False, True])
def test_long_work_and_backup_paths_preserve_identity_and_can_be_removed(root, rollback):
    # The source is below MAX_PATH, but the migration's extra directories exceed it.
    name = '字' * (235 - len(str(root / 'objects'))) + '.bin'
    saved = root / 'objects' / name
    saved.write_bytes(b'old long-path content')
    with manager(root) as migration:
        migration.prepare(initialize_database)
        op, state = next(migration._operations())
        assert state['root'] == str(root.resolve())
        assert len(str(op / 'backup' / 'objects' / name)) > 260
        assert (op / 'backup' / 'objects' / name).read_bytes() == saved.read_bytes()
        migration.before_start()
        if rollback:
            migration.startup_failed()
            assert read_identity(root)[0] == '3.5.1'
            assert saved.read_bytes() == b'old long-path content'
            assert not (op / 'discarded').exists()
        else:
            assert migration.confirm_ready() == []
            assert read_identity(root)[0] == '3.6.0'
        assert not (op / 'backup').exists()
        assert not (op / 'work').exists()


@pytest.mark.parametrize('deep', [False, pytest.param(True, marks=pytest.mark.skipif(sys.platform != 'win32', reason='Windows long SQLite path'))])
def test_readonly_database_uri_handles_literal_uri_characters(tmp_path, deep):
    from src.storage_migrator.contracts import read_database
    path = tmp_path / '数据库 #100%.sqlite3'
    if deep:
        path = tmp_path / ('nested-' * 18) / ('nested-' * 18) / path.name
    filesystem_path(path.parent).mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(filesystem_path(path))) as db:
        db.execute('CREATE TABLE saved(value TEXT)')
    with closing(read_database(path)) as db:
        assert db.execute('SELECT count(*) FROM saved').fetchone() == (0,)
        with pytest.raises(sqlite3.OperationalError, match='readonly'):
            db.execute("INSERT INTO saved VALUES ('must not write')")


@pytest.mark.skipif(sys.platform != 'win32', reason='Windows path spelling')
def test_extended_path_preserves_unc_and_is_idempotent():
    path = Path(r'\\server\share\folder')
    extended = filesystem_path(path)
    assert str(extended) == r'\\?\UNC\server\share\folder'
    assert filesystem_path(extended) == extended


@pytest.mark.parametrize('valid_identity', [True, False])
def test_recovery_of_marker_interrupted_before_atomic_replace(root, valid_identity):
    def crash(stage):
        if stage == 'copying':
            raise PowerLoss()
    with pytest.raises(PowerLoss), manager(root, failpoint=crash) as migration:
        migration.prepare(initialize_database)
    op, state = next(migration._operations())
    marker = op / 'work' / OWNER_FILE
    temporary = marker.with_suffix(marker.suffix + '.tmp')
    marker.replace(temporary)
    if not valid_identity:
        temporary.write_text(json.dumps({'id': state['id'], 'root': 'another-directory'}))
    with manager(root) as recovered:
        with pytest.raises(StorageError, match='已恢复旧数据'):
            recovered.prepare(initialize_database)
        assert read_identity(root)[0] == '3.5.1'
        assert (root / 'objects' / 'saved.txt').read_text(encoding='utf-8') == '用户已保存的成果'
        assert (op / 'work').exists() is not valid_identity
        if not valid_identity:
            assert temporary.exists()
