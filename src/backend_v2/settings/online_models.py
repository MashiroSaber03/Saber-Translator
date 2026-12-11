"""Online model cards and the resolution of stored model references."""

from __future__ import annotations

from copy import deepcopy
from itertools import chain
import json
from typing import Any, Mapping
from urllib.parse import urlsplit
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.engine import Connection

from src.backend_v2.auth.credential_broker import credential_reference
from src.backend_v2.auth.ownership import effective_owner_id
from src.backend_v2.font_matching.config import GEMINI_DECISIONS, ONLINE_PROVIDERS, model_supported
from src.backend_v2.runtime_profile import resolve_runtime_profile
from src.backend_v2.storage.defaults import DEFAULT_BROWSER_DOM_AGENT, default_translation_settings
from src.backend_v2.storage.schema import app_settings, credentials, credential_current_versions
from src.shared.ai_providers import (
    ONLINE_MODEL_RULES,
    get_provider_manifest,
    is_local_provider,
    provider_supports_capability,
)
from src.shared.http_config import is_local_service
from src.shared.openai_options import validate_and_clone_openai_extra_body

DOMAIN = "online_models"
CREDENTIAL_DOMAIN = "online_model_connection"
REFERENCE = "onlineModelId"
SLOT = "online"
EMPTY_CATALOG = {"providerDefaults": {}, "models": []}
DECISION_PROVIDERS = {"openai_decisions": "openai", "jev": "jev", GEMINI_DECISIONS: GEMINI_DECISIONS}
DEDICATED_TRANSLATION = frozenset(ONLINE_MODEL_RULES["operations"]["translation"]["providers"])
ROLE_OPERATIONS = ONLINE_MODEL_RULES["roles"]
INSIGHT_ROLES = {
    "vlm": "insight_vlm",
    "chat": "insight_chat",
    "embedding": "insight_embedding",
    "reranker": "insight_reranker",
    "imageGen": "insight_image_gen",
    "imageEdit": "insight_image_edit",
}
_CHAT_DEFAULTS = {
    "translation": "translation",
    "hq": "hqTranslation",
    "proofreading": "hqTranslation",
    "ai_vision_ocr": "aiVisionOcr",
    "plugin_agent": "pluginAgent",
}


def _request_options(domain: str, payload: dict[str, Any]) -> dict[str, Any] | None:
    if "openaiOptions" in payload:
        return payload["openaiOptions"]
    if domain == "browser_dom_agent":
        return deepcopy(DEFAULT_BROWSER_DOM_AGENT["openaiOptions"])
    section = _CHAT_DEFAULTS.get("proofreading" if domain.startswith("proofreading_") else domain)
    return default_translation_settings()[section]["openaiOptions"] if section else None


def identifier(value: object) -> str:
    if not isinstance(value, str):
        raise ValueError("在线模型或连接 ID 无效")
    try:
        if str(UUID(value)) != value:
            raise ValueError
    except ValueError:
        raise ValueError("在线模型或连接 ID 无效") from None
    return value


def is_card_id(value: object) -> bool:
    if not isinstance(value, str) or len(value) != 36:
        return False
    try:
        return identifier(value) == value
    except ValueError:
        return False


def role_operations(domain: str) -> list[str]:
    role = "proofreading" if domain.startswith("proofreading_") else domain
    return ROLE_OPERATIONS.get(role, [])


def allowed_operations(provider: str) -> set[str]:
    if is_local_provider(provider):
        return set()
    return {
        operation for operation, rule in ONLINE_MODEL_RULES["operations"].items()
        if provider in rule.get("providers", ())
        or (rule.get("protocol") and provider_supports_capability(provider, rule["protocol"]))
    }


def require_operation(provider: str, operation: object) -> str:
    if not isinstance(operation, str) or operation not in allowed_operations(provider):
        raise ValueError("此供应商接口不支持所选调用能力")
    return operation


def runtime_provider(provider: str) -> str:
    if provider == "baidu_ocr":
        return "baidu"
    return DECISION_PROVIDERS.get(provider, provider)


def model_name(provider: str, value: object) -> str:
    if not isinstance(value, str):
        raise ValueError("模型名必须是字符串")
    name = value.strip()
    if provider in DECISION_PROVIDERS:
        valid = model_supported(DECISION_PROVIDERS[provider], name)
    elif provider == "baidu_ocr":
        valid = name in {"standard", "high_precision"}
    elif provider in DEDICATED_TRANSLATION:
        valid = name == ""
    else:
        valid = bool(name)
    if not valid:
        raise ValueError("请选择此供应商支持的模型")
    return name


def secret_fields(provider: str) -> set[str]:
    if provider == "baidu_ocr":
        return {"baidu_api_key", "baidu_secret_key"}
    if provider in {"baidu_translate", "youdao_translate"}:
        return {"api_key", "app_secret"}
    return {"api_key"}


def supports_extra_body(operation: str) -> bool:
    return operation in {"text", "vision", "tools"}


def base_url(provider: str, value: object) -> str:
    if not isinstance(value, str):
        raise ValueError("服务地址必须是字符串")
    address = value.strip().rstrip("/")
    if provider in DECISION_PROVIDERS:
        default = ONLINE_PROVIDERS[DECISION_PROVIDERS[provider]][0]
    elif provider in DEDICATED_TRANSLATION or provider == "baidu_ocr":
        if address:
            raise ValueError("专用服务使用内置地址")
        return ""
    else:
        manifest = get_provider_manifest(provider)
        default = manifest.default_base_url or ""
    if not address and default:
        return ""  # The provider registry owns its default, including capability-specific URLs.
    try:
        url = urlsplit(address)
        if (url.scheme not in {"http", "https"} or not url.hostname or url.username is not None
                or url.password is not None or url.query or url.fragment
                or (url.port is not None and url.port < 1)):
            raise ValueError
    except ValueError:
        raise ValueError("服务地址必须是不含凭据、查询参数或片段的 HTTP(S) 基础地址") from None
    if address == default.rstrip("/"):
        return ""
    if not resolve_runtime_profile().allow_local_providers and is_local_service(address):
        raise ValueError("公开模式不支持本机服务地址")
    return address


def _validate_connection(value: object) -> dict[str, Any]:
    if not isinstance(value, dict) or set(value) != {"id", "provider", "baseUrl"}:
        raise ValueError("在线服务连接格式无效")
    provider = value["provider"]
    if not isinstance(provider, str) or not allowed_operations(provider):
        raise ValueError("在线服务连接无效")
    return {"id": identifier(value["id"]), "provider": provider, "baseUrl": base_url(provider, value["baseUrl"])}


def connection_index(catalog: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    connections: dict[str, dict[str, Any]] = {}
    for row in chain(catalog["providerDefaults"].values(), (model["connection"] for model in catalog["models"])):
        if connections.setdefault(row["id"], row) != row:
            raise ValueError("同一凭据引用的连接参数不一致")
    return connections


def validate_catalog(value: object) -> dict[str, Any]:
    if not isinstance(value, dict) or set(value) != {"providerDefaults", "models"}:
        raise ValueError("在线模型配置格式无效")
    if not isinstance(value["providerDefaults"], dict) or not isinstance(value["models"], list):
        raise ValueError("在线模型列表格式无效")
    defaults = {}
    for provider, row in value["providerDefaults"].items():
        connection = _validate_connection(row)
        if provider != connection["provider"]:
            raise ValueError("供应商预填值与连接不匹配")
        defaults[provider] = connection
    models: list[dict[str, Any]] = []
    model_ids: set[str] = set()
    model_keys: set[tuple[str, str, str]] = set()
    for row in value["models"]:
        if (not isinstance(row, dict)
                or set(row) - {"providerDisplayName"} != {"id", "connection", "modelName", "operation", "extraBody"}):
            raise ValueError("在线模型格式无效")
        model_id = identifier(row["id"])
        connection = _validate_connection(row["connection"])
        if model_id in model_ids:
            raise ValueError("在线模型 ID 重复")
        model_ids.add(model_id)
        provider = connection["provider"]
        name = model_name(provider, row["modelName"])
        operation = require_operation(provider, row["operation"])
        key = (connection["id"], name, operation)
        if key in model_keys:
            raise ValueError("该连接已添加这个模型的调用能力")
        model_keys.add(key)
        extra = validate_and_clone_openai_extra_body(row["extraBody"])
        if extra and not supports_extra_body(operation):
            raise ValueError("当前模型能力不使用附加请求字段")
        display_name = row.get("providerDisplayName", "")
        if not isinstance(display_name, str):
            raise ValueError("供应商显示名称必须是字符串")
        model = {"id": model_id, "connection": connection, "modelName": name, "operation": operation, "extraBody": extra}
        if display_name := display_name.strip():
            model["providerDisplayName"] = display_name
        models.append(model)
    catalog = {"providerDefaults": defaults, "models": models}
    connection_index(catalog)
    return catalog


def read_catalog(connection: Connection) -> dict[str, Any]:
    raw = connection.execute(select(app_settings.c.payload_json).where(
        app_settings.c.domain == DOMAIN, app_settings.c.owner_user_id == effective_owner_id(),
    )).scalar_one_or_none()
    return json.loads(raw) if raw is not None else EMPTY_CATALOG


def apply_provider_secret(section: dict[str, Any], secret: Mapping[str, Any]) -> None:
    """Present a common connection secret in the shape of the existing adapter."""
    if "ai_vision_provider" in section and "api_key" in secret:
        section["ai_vision_api_key"] = secret["api_key"]
    elif "app_secret" in secret:
        section.update(api_key=secret["api_key"], model_name=secret["app_secret"])
    else:
        section.update(secret)


class OnlineModels:
    def __init__(self, connection: Connection) -> None:
        catalog = read_catalog(connection)
        self.models = {row["id"]: row for row in catalog["models"]}
        self.connections = connection_index(catalog)
        browser = resolve_runtime_profile().browser_credentials
        if browser:
            self.versions = {key: credential_reference(CREDENTIAL_DOMAIN, key) for key in self.connections}
        elif self.connections:
            self.versions = dict(connection.execute(select(
                credentials.c.provider, credential_current_versions.c.credential_version_id,
            ).join(credential_current_versions).where(
                credentials.c.owner_user_id == effective_owner_id(),
                credentials.c.domain == CREDENTIAL_DOMAIN,
                credentials.c.provider.in_(self.connections),
            )).tuples().all())
        else:
            self.versions = {}

    def resolve(self, domain: str, model_id: str) -> dict[str, Any]:
        model = self.models.get(model_id)
        if model is None:
            raise ValueError("此功能引用的在线模型已不存在，请重新选择")
        operation = require_operation(model["connection"]["provider"], model["operation"])
        if operation not in role_operations(domain):
            raise ValueError("在线模型的调用能力不符合此功能要求")
        return model

    def materialize(
        self, domain: str, model_id: str, payload: Mapping[str, Any], *, runtime: bool,
    ) -> tuple[str, dict[str, Any], str | None]:
        model = self.resolve(domain, model_id)
        connection = model["connection"]
        effective = deepcopy(dict(payload))
        if domain == "ocr":
            effective["version"] = model["modelName"]
        else:
            effective.update(modelName=model["modelName"], customBaseUrl=connection["baseUrl"])
        if runtime:
            effective.pop(REFERENCE, None)
        else:
            effective[REFERENCE] = model_id
        if runtime and model["extraBody"]:
            options = _request_options(domain, effective)
            if options is not None:
                request = options["request"]
                field = "extra_body" if domain in {"insight_vlm", "insight_chat"} else "extraBody"
                request[field] = {**model["extraBody"], **request.get(field, {})}
                effective["openaiOptions"] = options
            elif domain == "web_import_agent":
                effective["extraBody"] = deepcopy(model["extraBody"])
        return runtime_provider(connection["provider"]), effective, self.versions.get(connection["id"])
