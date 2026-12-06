"""Split older multi-capability cards and translate saved function bindings."""

from contextlib import closing
from copy import deepcopy
import json
from pathlib import Path
import sqlite3
from uuid import NAMESPACE_URL, UUID, uuid5

from src.backend_v2.serialization import canonical_json
from src.backend_v2.settings import online_models as online
from src.backend_v2.settings.validation import model_selections
from src.shared.ai_providers import is_local_provider
from .v3_5_7 import _insert_secret


_LEGACY_GATEWAY_OPERATIONS = {"deepseek": {"embedding", "rerank"}, "volcano": {"rerank"}}


def convert(root: Path) -> None:
    with closing(sqlite3.connect(root / "saber.sqlite3")) as db, db:
        db.row_factory = sqlite3.Row
        db.execute("BEGIN IMMEDIATE")
        public = db.execute("SELECT runtime_profile FROM schema_metadata").fetchone()[0] == "public"
        for (owner,) in db.execute("SELECT DISTINCT owner_user_id FROM app_settings").fetchall():
            _convert_owner(db, owner, public)
        _convert_continuation_jobs(db)


def _convert_continuation_jobs(db: sqlite3.Connection) -> None:
    # Older continuation jobs used one image model even when they had reference images.
    updated = db.execute(
        "UPDATE jobs SET config_json=json_set(config_json,'$.imageEdit',json_extract(config_json,'$.imageGen')) "
        "WHERE kind='continuation' AND json_extract(config_json,'$.continuationAction') IN ('images','character_sheet') "
        "AND json_type(config_json,'$.imageGen')='object' AND json_type(config_json,'$.imageEdit') IS NULL "
        "RETURNING id"
    ).fetchall()
    db.executemany(
        "INSERT INTO job_credential_snapshots(job_id,credential_version_id,role) "
        "SELECT job_id,credential_version_id,'imageEdit' FROM job_credential_snapshots WHERE job_id=? AND role='imageGen'",
        updated,
    )


def _convert_owner(db: sqlite3.Connection, owner: str, public: bool) -> None:
    settings = list(db.execute("SELECT * FROM app_settings WHERE owner_user_id=?", (owner,)))
    existing = next((json.loads(row["payload_json"]) for row in settings if row["domain"] == online.DOMAIN),
                    online.EMPTY_CATALOG)
    # A separately configured gateway can still implement operations missing from a supplier's own API.
    gateway_ids = {
        card["connection"]["id"] for card in existing["models"]
        if set(card["tags"]).intersection(_LEGACY_GATEWAY_OPERATIONS.get(card["connection"]["provider"], ()))
        and online.base_url(card["connection"]["provider"], card["connection"]["baseUrl"])
    }

    def gateway_connection(connection):
        return {**connection, "provider": "custom"} if connection["id"] in gateway_ids else connection

    defaults = {supplier: service for supplier, service in existing["providerDefaults"].items()
                if service["id"] not in gateway_ids}
    for service in existing["providerDefaults"].values():
        if service["id"] in gateway_ids:
            defaults.setdefault("custom", gateway_connection(service))
    old_cards = {card["id"]: {**card, "connection": gateway_connection(card["connection"])}
                 for card in existing["models"]}
    cards = {}
    split_cards = {}
    card_sources = {}
    bindings = {}
    options = {}

    def add_card(old, operation):
        pair = (old["id"], operation)
        if pair in split_cards:
            return split_cards[pair]
        first = old["id"] not in cards
        card_id = old["id"] if first else str(uuid5(UUID(old["id"]), operation))
        cards[card_id] = {
            "id": card_id, "connection": old["connection"], "modelName": old["modelName"],
            "operation": operation,
            "extraBody": old["extraBody"] if online.supports_extra_body(operation) else {},
        }
        split_cards[pair] = card_id
        card_sources[card_id] = old
        return card_id

    def save_options(domain, card_id, payload, revision):
        options[(domain, card_id)] = payload
        db.execute(
            "INSERT INTO provider_settings(owner_user_id,domain,provider,payload_json,revision) VALUES(?,?,?,?,?) "
            "ON CONFLICT(owner_user_id,domain,provider) DO UPDATE SET payload_json=excluded.payload_json,"
            "credential_version_id=NULL,revision=max(provider_settings.revision,excluded.revision)",
            (owner, domain, card_id, canonical_json(payload), revision),
        )

    rows = db.execute(
        "SELECT p.*, v.secret_json FROM provider_settings p LEFT JOIN credential_versions v "
        "ON v.id=p.credential_version_id WHERE p.owner_user_id=? ORDER BY p.domain,p.provider",
        (owner,),
    ).fetchall()
    for row in rows:
        domain, provider = row["domain"], row["provider"]
        accepted = online.role_operations(domain.removeprefix("browser_extension:"))
        if not accepted or _local(provider):
            continue
        payload = json.loads(row["payload_json"])
        card_id = payload.pop(online.REFERENCE, None)
        if card_id is None:
            supplier = {"ocr": "baidu_ocr", "font_matching": "openai_decisions"}.get(domain, provider)
            if domain == "font_matching" and provider != "openai":
                supplier = provider
        else:
            supplier = old_cards[card_id]["connection"]["provider"]
        eligible = [operation for operation in accepted if operation in online.allowed_operations(supplier)]
        if not eligible and set(accepted).intersection(_LEGACY_GATEWAY_OPERATIONS.get(supplier, ())):
            if card_id is None and online.base_url(supplier, payload.get("customBaseUrl", "")):
                supplier = "custom"
                eligible = [operation for operation in accepted if operation in online.allowed_operations(supplier)]
            else:
                db.execute("DELETE FROM provider_settings WHERE owner_user_id=? AND domain=? AND provider=?",
                           (owner, domain, provider))
        if not eligible:
            continue
        operation = eligible[0]
        legacy_secret = None
        if card_id is None:
            model = payload.get("version", "standard") if operation == "ocr" else payload.get("modelName", "")
            legacy_secret = json.loads(row["secret_json"]) if row["secret_json"] else {}
            if "ai_vision_api_key" in legacy_secret:
                legacy_secret = {"api_key": legacy_secret["ai_vision_api_key"]}
            if supplier in {"baidu_translate", "youdao_translate"}:
                legacy_secret = {"api_key": legacy_secret.get("api_key", ""), "app_secret": model}
                model = ""
            if not model and (supplier not in online.DEDICATED_TRANSLATION or (not public and not any(legacy_secret.values()))):
                continue
            configured_address = payload.get("customBaseUrl", "")
            try:
                address = online.base_url(supplier, configured_address)
            except ValueError:
                if isinstance(configured_address, str) and not configured_address.strip():
                    continue  # Preserve settings that still need a required address.
                raise
            model = online.model_name(supplier, model)
            connection_id = str(uuid5(NAMESPACE_URL, f"saber/online-models/{domain}/{provider}")) if public else str(
                uuid5(NAMESPACE_URL, f"saber/atomic-card-connection/{owner}/{domain}/{provider}")
            )
            service = {
                "id": connection_id, "provider": supplier,
                "baseUrl": address,
            }
            defaults.setdefault(supplier, service)
            card_id = str(uuid5(UUID(connection_id), model))
            old = {"id": card_id, "connection": service, "modelName": model, "extraBody": {}}
            if not public and any(legacy_secret.values()):
                _insert_secret(db, owner, connection_id, canonical_json(legacy_secret))
        else:
            old = old_cards[card_id]
        if domain == "ocr":
            payload.pop("version", None)
        else:
            payload.pop("modelName", None)
            payload.pop("customBaseUrl", None)
        new_id = add_card(old, operation)
        bindings[(domain, provider)] = new_id
        save_options(domain, new_id, payload, row["revision"])
        if domain == "insight_image_gen":
            edit_id = add_card(old, "imageToImage")
            bindings[("insight_image_edit", provider)] = edit_id
            save_options("insight_image_edit", edit_id, payload, row["revision"])
        # In public mode these providers stored the other credential half in the browser.
        # Keep the legacy half available to the existing browser credential transfer.
        if not (public and legacy_secret and legacy_secret.get("app_secret")):
            db.execute("DELETE FROM provider_settings WHERE owner_user_id=? AND domain=? AND provider=?",
                       (owner, domain, provider))

    for old in old_cards.values():
        provider = old["connection"]["provider"]
        equivalents = {
            "text": ("translation",) if provider in online.DEDICATED_TRANSLATION else ("text",),
            "vision": ("ocr",) if provider == "baidu_ocr" else ("vision",),
            "imageGen": ("textToImage", "imageToImage"),
        }
        available = online.allowed_operations(provider)
        for tag in old["tags"]:
            for operation in equivalents.get(tag, (tag,)):
                if operation in available:
                    add_card(old, operation)

    def select(domain, previous):
        if previous in cards or _local(previous):
            return previous
        return bindings.get((domain, previous), online.SLOT)

    def convert_payload(domain, data):
        if domain == "translation":
            _convert_translation(data, select)
        elif domain == "insight":
            data["imageEdit"] = {"provider": select("insight_image_edit", data["imageGen"]["provider"])}
            same_model = data["chat"].pop("useSameAsVlm", False)
            for section, role in online.INSIGHT_ROLES.items():
                data[section]["provider"] = select(role, data[section]["provider"])
            if same_model:
                visual_id = data["vlm"]["provider"]
                if visual_id in cards:
                    text_id = add_card(card_sources[visual_id], "text")
                    data["chat"]["provider"] = text_id
                    if ("insight_chat", text_id) not in options:
                        visual_options = options[("insight_vlm", visual_id)]
                        save_options("insight_chat", text_id, {"openaiOptions": visual_options["openaiOptions"]}, 1)
                else:
                    data["chat"]["provider"] = visual_id
        elif domain == "web_import":
            agent = data["agent"]
            agent["provider"] = select("web_import_agent", agent["provider"])
        elif domain in {"font_matching", "browser_dom_agent", "browser_extension:browser_dom_agent"}:
            data["provider"] = select(domain, data["provider"])

    for row in settings:
        previous = json.loads(row["payload_json"])
        data = deepcopy(previous)
        convert_payload(row["domain"], data)
        if data != previous:
            db.execute("UPDATE app_settings SET payload_json=?,revision=revision+1 WHERE owner_user_id=? AND domain=?",
                       (canonical_json(data), owner, row["domain"]))
    for table, key, query, field in (
        ("book_settings", "book_id", "SELECT s.* FROM book_settings s JOIN books b ON b.id=s.book_id "
         "WHERE b.owner_user_id=? AND s.domain='insight'", "payload_json"),
        ("chapters", "id", "SELECT c.* FROM chapters c JOIN books b ON b.id=c.book_id WHERE b.owner_user_id=?",
         "settings_memory_json"),
    ):
        for row in db.execute(query, (owner,)).fetchall():
            previous = json.loads(row[field])
            data = deepcopy(previous)
            convert_payload("insight" if table == "book_settings" else "translation", data)
            if data != previous:
                revision = "revision" if table == "book_settings" else "settings_memory_revision"
                domain_condition = " AND domain='insight'" if table == "book_settings" else ""
                db.execute(f"UPDATE {table} SET {field}=?,{revision}={revision}+1 WHERE {key}=?{domain_condition}",
                           (canonical_json(data), row[key]))
    catalog = online.validate_catalog({"providerDefaults": defaults, "models": list(cards.values())})
    db.execute(
        "INSERT INTO app_settings(owner_user_id,domain,payload_json) VALUES(?,?,?) "
        "ON CONFLICT(owner_user_id,domain) DO UPDATE SET payload_json=excluded.payload_json,revision=app_settings.revision+1",
        (owner, online.DOMAIN, canonical_json(catalog)),
    )


def _local(provider: str) -> bool:
    return provider == "valen" or is_local_provider(provider)


def _convert_translation(data, select):
    for role, selected in model_selections("translation", data):
        previous = selected.get("provider", "baidu" if role == "ocr" else online.SLOT)
        selected["provider"] = select(role, previous)
        if not _local(selected["provider"]):
            for field in ("modelName", "customBaseUrl", "version"):
                selected.pop(field, None)
