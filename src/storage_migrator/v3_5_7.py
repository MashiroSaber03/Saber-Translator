"""Consolidate saved model and connection parameters in the existing settings tables."""

from collections import defaultdict
from contextlib import closing
import hashlib
import json
from pathlib import Path
import sqlite3
from uuid import NAMESPACE_URL, uuid4, uuid5

from src.backend_v2.serialization import canonical_json
from src.backend_v2.settings import online_models as online
from src.shared.ai_providers import get_provider_manifest


_ROLE_TAGS = {
    "translation": ["text"], "hq": ["text", "vision"], "proofreading": ["text", "vision"],
    "ai_vision_ocr": ["vision"], "ocr": ["vision"],
    "insight_vlm": ["vision"], "insight_chat": ["text"], "insight_embedding": ["embedding"],
    "insight_reranker": ["rerank"], "insight_image_gen": ["imageGen"],
    "plugin_agent": ["text"], "browser_dom_agent": ["text"],
    "web_import_agent": ["text", "tools"], "font_matching": ["decision"],
}


def convert(root: Path) -> None:
    with closing(sqlite3.connect(root / "saber.sqlite3")) as db, db:
        db.row_factory = sqlite3.Row
        db.execute("BEGIN IMMEDIATE")
        public = db.execute("SELECT runtime_profile FROM schema_metadata").fetchone()[0] == "public"
        owners = db.execute("SELECT DISTINCT owner_user_id FROM app_settings").fetchall()
        for (owner,) in owners:
            _convert_owner(db, owner, public)


def _convert_owner(db: sqlite3.Connection, owner: str, public: bool) -> None:
    if db.execute("SELECT 1 FROM app_settings WHERE owner_user_id=? AND domain=?", (owner, online.DOMAIN)).fetchone():
        return
    connections = {}
    models = {}
    bindings = defaultdict(list)

    def add(provider, address, name, tags, secret, legacy_domain, legacy_provider):
        address = online.base_url(provider, address)
        secret_payload = canonical_json(secret)
        identity = (provider, address, (legacy_domain, legacy_provider) if public else secret_payload)
        connection = connections.get(identity)
        if connection is None:
            connection_id = str(uuid5(NAMESPACE_URL, f"saber/online-models/{legacy_domain}/{legacy_provider}")) if public else str(uuid4())
            connection = {"id": connection_id, "provider": provider, "baseUrl": address}
            connections[identity] = connection
            if not public and secret and any(secret.values()):
                _insert_secret(db, owner, connection_id, secret_payload)
        key = (connection["id"], name)
        if key not in models:
            models[key] = {"id": str(uuid4()), "connectionId": connection["id"],
                           "modelName": name, "tags": [], "extraBody": {}}
        model = models[key]
        model["tags"] = sorted(set(model["tags"]).union(tags))
        return model

    rows = db.execute(
        "SELECT p.*, cv.secret_json FROM provider_settings p LEFT JOIN credential_versions cv "
        "ON cv.id=p.credential_version_id WHERE p.owner_user_id=? ORDER BY p.domain,p.provider",
        (owner,),
    ).fetchall()
    for row in rows:
        domain = row["domain"].removeprefix("browser_extension:")
        role = "proofreading" if domain.startswith("proofreading_") else domain
        if role not in _ROLE_TAGS or row["provider"] == "valen":
            continue
        provider = row["provider"]
        payload = json.loads(row["payload_json"])
        secret = json.loads(row["secret_json"]) if row["secret_json"] else {}
        name = payload.get("modelName", "").strip()
        if role == "ocr":
            provider, name = "baidu_ocr", payload.get("version", "standard")
        elif role == "font_matching" and provider == "openai":
            provider = "openai_decisions"
        elif provider in online.DEDICATED_TRANSLATION:
            if provider != "caiyun":
                if public:  # The other credential half is in the browser.
                    continue
                secret = {"api_key": secret.get("api_key", ""), "app_secret": name}
            name = ""
        elif not name:
            continue
        if "ai_vision_api_key" in secret:
            secret = {"api_key": secret["ai_vision_api_key"]}
        try:
            tags = _ROLE_TAGS[role]
            if provider not in {*online.DECISION_PROVIDERS, "baidu_ocr"} and get_provider_manifest(provider).is_local:
                continue
            if role == "font_matching" and not online.model_supported(row["provider"], name):
                continue
            model = add(provider, payload.get("customBaseUrl", ""), name, tags, secret, row["domain"], row["provider"])
        except ValueError:
            continue  # An unusable legacy profile can still be edited through its replacement.
        payload.pop("modelName", None)
        payload.pop("customBaseUrl", None)
        if role == "ocr":
            payload.pop("version", None)
        payload[online.REFERENCE] = model["id"]
        request = payload.get("openaiOptions", {}).get("request", {})
        field = "extra_body" if domain in {"insight_vlm", "insight_chat"} else "extraBody"
        extra = request.get(field, {}) if provider not in online.DEDICATED_TRANSLATION and set(tags) & {"text", "vision"} else {}
        bindings[model["id"]].append((row, payload, extra))

    saved_presets = db.execute(
        "SELECT payload_json FROM app_settings WHERE owner_user_id=? AND domain='custom_ai_profiles'", (owner,),
    ).fetchone()
    if saved_presets:
        for preset in json.loads(saved_presets["payload_json"])["profiles"]:
            old_key = db.execute(
                "SELECT v.secret_json FROM credentials c JOIN credential_current_versions n ON n.credential_id=c.id "
                "JOIN credential_versions v ON v.id=n.credential_version_id "
                "WHERE c.owner_user_id=? AND c.domain='custom_ai_profile' AND c.provider=?",
                (owner, preset["id"]),
            ).fetchone()
            tags = {
                "chatVision": ["text", "vision"],
                "embedding": ["embedding"],
                "reranker": ["rerank"],
                "imageGen": ["imageGen"],
            }[preset["kind"]]
            try:
                add("custom", preset["baseUrl"], preset["model"], tags,
                    json.loads(old_key[0]) if old_key else {}, "custom_ai_profile", preset["id"])
            except ValueError:
                continue

    for model in models.values():
        rows = bindings.get(model["id"], [])
        if not rows:
            continue
        requests = [extra for _, _, extra in rows]
        shared = {key: value for key, value in requests[0].items()
                  if all(key in other and other[key] == value for other in requests[1:])}
        model["extraBody"] = shared
        for row, payload, extra in rows:
            for key in shared:
                extra.pop(key)
            _update_provider(db, row, payload)
    catalog = {"connections": list(connections.values()), "models": list(models.values())}
    db.execute("INSERT INTO app_settings(owner_user_id,domain,payload_json) VALUES(?,?,?)",
               (owner, online.DOMAIN, canonical_json(catalog)))
    db.execute("DELETE FROM app_settings WHERE owner_user_id=? AND domain='custom_ai_profiles'", (owner,))


def _update_provider(db, row, payload):
    db.execute("UPDATE provider_settings SET payload_json=?,credential_version_id=NULL,revision=revision+1 "
               "WHERE owner_user_id=? AND domain=? AND provider=?",
               (canonical_json(payload), row["owner_user_id"], row["domain"], row["provider"]))


def _insert_secret(db, owner, connection_id, payload):
    secret_id, version_id = str(uuid4()), str(uuid4())
    db.execute("INSERT INTO credentials(id,owner_user_id,domain,provider) VALUES(?,?,?,?)",
               (secret_id, owner, online.CREDENTIAL_DOMAIN, connection_id))
    db.execute("INSERT INTO credential_versions(id,credential_id,version,secret_json,key_fingerprint) VALUES(?,?,1,?,?)",
               (version_id, secret_id, payload, hashlib.sha256(payload.encode()).hexdigest()))
    db.execute("INSERT INTO credential_current_versions(credential_id,credential_version_id,revision) VALUES(?,?,1)",
               (secret_id, version_id))
